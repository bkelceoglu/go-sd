package studio

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/bkelceoglu/go-sd/config"
	"github.com/bkelceoglu/go-sd/engine"
)

// CivitaiSearchQuery encapsulates Civitai REST API /models filter parameters.
type CivitaiSearchQuery struct {
	Query     string
	Tag       string
	Type      string
	BaseModel string
	Sort      string
	Cursor    string
	NSFW      bool
	Limit     int
}

// CivitaiModelFile describes a downloadable .safetensors artifact for a model version.
type CivitaiModelFile struct {
	VersionID    int      `json:"version_id"`
	VersionName  string   `json:"version_name"`
	BaseModel    string   `json:"base_model"`
	Filename     string   `json:"filename"`
	DownloadURL  string   `json:"download_url"`
	SizeGB       float64  `json:"size_gb,omitzero"`
	TrainedWords []string `json:"trained_words,omitempty"`
	IsInstalled  bool     `json:"is_installed"`
	IsSDXL       bool     `json:"is_sdxl"`
}

// CivitaiModelItem summarizes a Civitai repository and its compatible files.
type CivitaiModelItem struct {
	ID          int                `json:"id"`
	Name        string             `json:"name"`
	Author      string             `json:"author"`
	Type        string             `json:"type"`
	NSFW        bool               `json:"nsfw"`
	Downloads   int                `json:"downloads"`
	Likes       int                `json:"likes"`
	Tags        []string           `json:"tags,omitempty"`
	Files       []CivitaiModelFile `json:"files"`
	IsInstalled bool               `json:"is_installed"`
	ModelURL    string             `json:"model_url"`
}

// CivitaiSearchResponse holds paginated Civitai model results and any search-rule notice.
type CivitaiSearchResponse struct {
	Items      []CivitaiModelItem `json:"items"`
	NextCursor string             `json:"next_cursor,omitempty"`
	HasNext    bool               `json:"has_next"`
	Notice     string             `json:"notice,omitempty"`
}

// CivitaiDownloadRequest requests downloading a specific Civitai file.
type CivitaiDownloadRequest struct {
	ModelID      int      `json:"model_id"`
	VersionID    int      `json:"version_id"`
	Name         string   `json:"name"`
	Filename     string   `json:"filename"`
	DownloadURL  string   `json:"download_url"`
	TargetType   string   `json:"target_type"`
	TrainedWords []string `json:"trained_words,omitempty"`
	Tags         []string `json:"tags,omitempty"`
}

// CivitaiClient queries Civitai REST APIs without storing or logging user API tokens.
type CivitaiClient struct {
	modelsDir  string
	loraDir    string
	cfg        config.Civitai
	httpClient *http.Client
}

// NewCivitaiClient initializes a Civitai Hub REST API client.
func NewCivitaiClient(modelsDir, loraDir string, cfg config.Civitai) *CivitaiClient {
	cfg.BaseURL = strings.TrimRight(cmp.Or(cfg.BaseURL, "https://civitai.com/api/v1"), "/")
	timeout := time.Duration(cmp.Or(cfg.APITimeoutSec, 15)) * time.Second
	return &CivitaiClient{
		modelsDir:  modelsDir,
		loraDir:    loraDir,
		cfg:        cfg,
		httpClient: &http.Client{Timeout: timeout},
	}
}

func sanitizeCivitaiQuery(rawQuery string, nsfw bool) (cleanQuery string, effectiveNSFW bool, notice string) {
	effectiveNSFW = nsfw
	tokens := strings.Fields(rawQuery)
	kept := make([]string, 0, len(tokens))
	strippedAny := false

	for _, tok := range tokens {
		norm := strings.ToLower(strings.Trim(tok, ",.;:!?()[]{}\"'"))
		switch norm {
		case "nsfw", "xxx", "+18", "18+":
			effectiveNSFW = true
			strippedAny = true
		default:
			kept = append(kept, tok)
		}
	}
	cleanQuery = strings.TrimSpace(strings.Join(kept, " "))
	if strippedAny {
		notice = "Removed restricted keyword (nsfw/+18/xxx) from search text and enabled the +18 / NSFW filter to avoid Civitai content-rule blocking."
	}
	return cleanQuery, effectiveNSFW, notice
}

// Search queries Civitai /models using cursor pagination and optional Bearer token authentication.
func (c *CivitaiClient) Search(ctx context.Context, params CivitaiSearchQuery, token string) (*CivitaiSearchResponse, error) {
	cleanQuery, effectiveNSFW, notice := sanitizeCivitaiQuery(params.Query, params.NSFW)
	params.Query = cleanQuery
	params.NSFW = effectiveNSFW

	apiURL := c.buildSearchURL(params)
	rawPayload, err := c.fetchModelsPayload(ctx, apiURL, strings.TrimSpace(token))
	if err != nil {
		return nil, err
	}

	items := make([]CivitaiModelItem, 0, len(rawPayload.Items))
	for _, rawItem := range rawPayload.Items {
		if converted, ok := c.convertModelItem(rawItem, params); ok {
			items = append(items, converted)
		}
	}

	nextCursor := rawPayload.Metadata.NextCursor
	return &CivitaiSearchResponse{
		Items:      items,
		NextCursor: nextCursor,
		HasNext:    nextCursor != "",
		Notice:     notice,
	}, nil
}

func (c *CivitaiClient) buildSearchURL(params CivitaiSearchQuery) string {
	q := url.Values{}
	limit := cmp.Or(params.Limit, c.cfg.DefaultPageLimit, 10)
	q.Set("limit", strconv.Itoa(min(max(limit, 1), 50)))

	modelType := cmp.Or(strings.TrimSpace(params.Type), "Checkpoint")
	q.Set("types", modelType)
	q.Set("sort", cmp.Or(strings.TrimSpace(params.Sort), "Most Downloaded"))
	q.Set("nsfw", strconv.FormatBool(params.NSFW))

	if bm := strings.TrimSpace(params.BaseModel); bm != "" && !strings.EqualFold(bm, "All") {
		q.Set("baseModels", bm)
	}
	if strings.TrimSpace(params.Query) != "" {
		q.Set("query", strings.TrimSpace(params.Query))
	}
	if strings.TrimSpace(params.Tag) != "" {
		q.Set("tag", strings.TrimSpace(params.Tag))
	}
	if strings.TrimSpace(params.Cursor) != "" {
		q.Set("cursor", strings.TrimSpace(params.Cursor))
	}
	return fmt.Sprintf("%s/models?%s", c.cfg.BaseURL, q.Encode())
}

type civitaiAPIResponse struct {
	Items    []civitaiAPIItem `json:"items"`
	Metadata struct {
		NextCursor string `json:"nextCursor"`
	} `json:"metadata"`
}

type civitaiAPIItem struct {
	ID      int      `json:"id"`
	Name    string   `json:"name"`
	Type    string   `json:"type"`
	NSFW    bool     `json:"nsfw"`
	Tags    []string `json:"tags"`
	Creator struct {
		Username string `json:"username"`
	} `json:"creator"`
	Stats struct {
		DownloadCount int `json:"downloadCount"`
		ThumbsUpCount int `json:"thumbsUpCount"`
	} `json:"stats"`
	ModelVersions []civitaiAPIVersion `json:"modelVersions"`
}

type civitaiAPIVersion struct {
	ID           int             `json:"id"`
	Name         string          `json:"name"`
	BaseModel    string          `json:"baseModel"`
	TrainedWords []string        `json:"trainedWords"`
	Files        []civitaiAPIFil `json:"files"`
}

type civitaiAPIFil struct {
	Name        string  `json:"name"`
	Type        string  `json:"type"`
	Primary     bool    `json:"primary"`
	SizeKB      float64 `json:"sizeKB"`
	DownloadURL string  `json:"downloadUrl"`
}

func (c *CivitaiClient) fetchModelsPayload(ctx context.Context, apiURL, token string) (*civitaiAPIResponse, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, apiURL, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "go-sd/0.1")
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("querying Civitai API: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
		return nil, fmt.Errorf("Civitai API token required or invalid (HTTP %d)", resp.StatusCode)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("Civitai API returned HTTP %d", resp.StatusCode)
	}

	var payload civitaiAPIResponse
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		return nil, fmt.Errorf("parsing Civitai response: %w", err)
	}
	return &payload, nil
}

func (c *CivitaiClient) convertModelItem(raw civitaiAPIItem, params CivitaiSearchQuery) (CivitaiModelItem, bool) {
	files := c.collectModelFiles(raw.ModelVersions, raw.Type, params.BaseModel)
	if len(files) == 0 {
		return CivitaiModelItem{}, false
	}

	anyInstalled := slices.ContainsFunc(files, func(f CivitaiModelFile) bool {
		return f.IsInstalled
	})
	tags := raw.Tags
	if len(tags) > 8 {
		tags = tags[:8]
	}

	webBase := strings.TrimSuffix(c.cfg.BaseURL, "/api/v1")
	return CivitaiModelItem{
		ID:          raw.ID,
		Name:        raw.Name,
		Author:      cmp.Or(raw.Creator.Username, "community"),
		Type:        raw.Type,
		NSFW:        raw.NSFW,
		Downloads:   raw.Stats.DownloadCount,
		Likes:       raw.Stats.ThumbsUpCount,
		Tags:        tags,
		Files:       files,
		IsInstalled: anyInstalled,
		ModelURL:    fmt.Sprintf("%s/models/%d", webBase, raw.ID),
	}, true
}

func (c *CivitaiClient) collectModelFiles(versions []civitaiAPIVersion, modelType, desiredBase string) []CivitaiModelFile {
	matched := []CivitaiModelFile{}
	fallback := []CivitaiModelFile{}
	filterByBase := desiredBase != "" && !strings.EqualFold(desiredBase, "All")

	for _, ver := range versions {
		fileEntry, ok := pickSafetensorsFile(ver, modelType, c)
		if !ok {
			continue
		}
		if filterByBase && baseModelMatches(ver.BaseModel, desiredBase) {
			matched = append(matched, fileEntry)
		} else {
			fallback = append(fallback, fileEntry)
		}
	}
	if len(matched) > 0 {
		return capFileList(matched, 4)
	}
	return capFileList(fallback, 4)
}

func pickSafetensorsFile(ver civitaiAPIVersion, modelType string, c *CivitaiClient) (CivitaiModelFile, bool) {
	var best *civitaiAPIFil
	for i := range ver.Files {
		f := &ver.Files[i]
		if !strings.HasSuffix(strings.ToLower(f.Name), ".safetensors") || f.DownloadURL == "" {
			continue
		}
		if best == nil || (f.Primary && !best.Primary) || (strings.EqualFold(f.Type, "Model") && !strings.EqualFold(best.Type, "Model")) {
			best = f
		}
	}
	if best == nil {
		return CivitaiModelFile{}, false
	}
	return CivitaiModelFile{
		VersionID:    ver.ID,
		VersionName:  ver.Name,
		BaseModel:    ver.BaseModel,
		Filename:     filepath.Base(best.Name),
		DownloadURL:  best.DownloadURL,
		SizeGB:       best.SizeKB / (1024 * 1024),
		TrainedWords: ver.TrainedWords,
		IsInstalled:  c.isFileInstalled(filepath.Base(best.Name), modelType),
		IsSDXL:       isSDXLCompatibleBase(ver.BaseModel),
	}, true
}

func (c *CivitaiClient) isFileInstalled(filename, modelType string) bool {
	targetDir := c.modelsDir
	if strings.EqualFold(modelType, "LORA") && c.loraDir != "" {
		targetDir = c.loraDir
	}
	if targetDir == "" {
		return false
	}
	_, err := os.Stat(filepath.Join(targetDir, filename))
	return err == nil
}

func baseModelMatches(actual, desired string) bool {
	return strings.Contains(strings.ToLower(actual), strings.ToLower(strings.TrimSpace(desired)))
}

func isSDXLCompatibleBase(baseModel string) bool {
	lower := strings.ToLower(baseModel)
	return strings.Contains(lower, "sdxl") ||
		strings.Contains(lower, "pony") ||
		strings.Contains(lower, "illustrious")
}

func capFileList(files []CivitaiModelFile, limit int) []CivitaiModelFile {
	if len(files) <= limit {
		return files
	}
	return files[:limit]
}

func (s *Server) handleCivitaiSearch(w http.ResponseWriter, r *http.Request) {
	if s.civitai == nil {
		writeError(w, http.StatusServiceUnavailable, "Civitai client is not configured")
		return
	}
	limit, _ := strconv.Atoi(r.URL.Query().Get("limit"))
	nsfw := strings.EqualFold(r.URL.Query().Get("nsfw"), "true")
	token := strings.TrimSpace(r.Header.Get("X-Civitai-Token"))

	params := CivitaiSearchQuery{
		Query:     r.URL.Query().Get("q"),
		Tag:       r.URL.Query().Get("tag"),
		Type:      cmp.Or(r.URL.Query().Get("type"), "Checkpoint"),
		BaseModel: cmp.Or(r.URL.Query().Get("base_model"), "SDXL 1.0"),
		Sort:      cmp.Or(r.URL.Query().Get("sort"), "Most Downloaded"),
		Cursor:    r.URL.Query().Get("cursor"),
		NSFW:      nsfw,
		Limit:     limit,
	}

	res, err := s.civitai.Search(r.Context(), params, token)
	if err != nil {
		log.Printf("[STUDIO ERROR] Civitai search failed: %v", err)
		writeError(w, http.StatusBadGateway, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleCivitaiDownload(w http.ResponseWriter, r *http.Request) {
	var req CivitaiDownloadRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON payload")
		return
	}
	filename := filepath.Base(strings.TrimSpace(req.Filename))
	if filename == "" || !strings.HasSuffix(strings.ToLower(filename), ".safetensors") {
		writeError(w, http.StatusBadRequest, "only .safetensors files can be downloaded from Civitai")
		return
	}
	dlURL := strings.TrimSpace(req.DownloadURL)
	if !strings.HasPrefix(dlURL, "https://") && !strings.HasPrefix(dlURL, "http://127.0.0.1") {
		writeError(w, http.StatusBadRequest, "valid HTTPS download_url is required")
		return
	}

	engineTarget := engine.EngineIPEX
	if strings.EqualFold(req.TargetType, "LORA") {
		engineTarget = engine.EngineLora
	}
	token := strings.TrimSpace(r.Header.Get("X-Civitai-Token"))
	repoLabel := fmt.Sprintf("civitai/%d", req.ModelID)

	var onComplete func(string)
	if engineTarget == engine.EngineLora && s.pathsCfg.LoraDir != "" {
		onComplete = func(_ string) {
			s.registerCivitaiLora(req, filename)
		}
	}

	task, err := s.downloader.StartExternalDownload(ExternalDownloadSpec{
		TaskID:      fmt.Sprintf("%s/%s", repoLabel, filename),
		RepoID:      repoLabel,
		Filename:    filename,
		DownloadURL: dlURL,
		Engine:      engineTarget,
		BearerToken: token,
		OnComplete:  onComplete,
	})
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusAccepted, task)
}

func (s *Server) registerCivitaiLora(req CivitaiDownloadRequest, filename string) {
	id := strings.TrimSuffix(filename, filepath.Ext(filename))
	keywords := extractLoraKeywords(req.Name, id)
	for _, tag := range req.Tags {
		cleaned := strings.ToLower(strings.TrimSpace(tag))
		if cleaned != "" && cleaned != "lora" && cleaned != "sdxl" && !slices.Contains(keywords, cleaned) {
			keywords = append(keywords, cleaned)
		}
	}
	_ = NewLoraStore(s.pathsCfg.LoraDir).RegisterIfMissing(LoraEntry{
		ID:            id,
		Name:          cmp.Or(strings.TrimSpace(req.Name), id),
		Filename:      filename,
		DefaultWeight: 0.7,
		TriggerWords:  strings.Join(req.TrainedWords, ", "),
		Keywords:      keywords,
	})
}
