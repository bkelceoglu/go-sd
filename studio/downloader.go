package studio

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/bkelceoglu/go-sd/config"
	"github.com/bkelceoglu/go-sd/engine"
)

// HFModelFile represents a downloadable checkpoint or OpenVINO package in a Hub repository.
type HFModelFile struct {
	Filename    string  `json:"filename"`
	DownloadURL string  `json:"download_url"`
	SizeGB      float64 `json:"size_gb,omitzero"`
	IsInstalled bool    `json:"is_installed"`
}

// HFModelItem represents a compatible Hub repository candidate.
type HFModelItem struct {
	ID           string        `json:"id"`
	Name         string        `json:"name"`
	Author       string        `json:"author"`
	Downloads    int           `json:"downloads"`
	Likes        int           `json:"likes"`
	LastModified string        `json:"last_modified"`
	PipelineTag  string        `json:"pipeline_tag"`
	Engine       string        `json:"engine"`
	Files        []HFModelFile `json:"files"`
	IsInstalled  bool          `json:"is_installed"`
}

// HFModelDetail provides rich metadata for the model inspector drawer.
type HFModelDetail struct {
	ID          string   `json:"id"`
	Name        string   `json:"name"`
	Author      string   `json:"author"`
	BaseModel   string   `json:"base_model,omitempty"`
	License     string   `json:"license,omitempty"`
	PipelineTag string   `json:"pipeline_tag,omitempty"`
	Downloads   int      `json:"downloads"`
	Likes       int      `json:"likes"`
	Tags        []string `json:"tags,omitempty"`
	Summary     string   `json:"summary,omitempty"`
	HFURL       string   `json:"hf_url"`
}

// HFSearchResponse contains paginated Hub search results.
type HFSearchResponse struct {
	Items      []HFModelItem `json:"items"`
	Page       int           `json:"page"`
	Limit      int           `json:"limit"`
	TotalFound int           `json:"total_found"`
	TotalPages int           `json:"total_pages"`
	HasPrev    bool          `json:"has_prev"`
	HasNext    bool          `json:"has_next"`
	Engine     string        `json:"engine"`
}

// DownloadTask tracks an active or completed Hub download.
type DownloadTask struct {
	ID              string    `json:"id"`
	RepoID          string    `json:"repo_id"`
	Filename        string    `json:"filename"`
	Engine          string    `json:"engine"`
	Status          string    `json:"status"`
	DownloadedBytes int64     `json:"downloaded_bytes"`
	TotalBytes      int64     `json:"total_bytes"`
	Percentage      int       `json:"percentage"`
	SpeedMBps       float64   `json:"speed_mbps"`
	ETASeconds      int       `json:"eta_seconds"`
	Error           string    `json:"error,omitempty"`
	StartTime       time.Time `json:"start_time"`
	cancelFunc      context.CancelFunc
}

type hfTreeEntry struct {
	Type string `json:"type"`
	Path string `json:"path"`
	Size int64  `json:"size"`
}

type streamSpec struct {
	task           *DownloadTask
	fileURL        string
	destPath       string
	downloaded     *int64
	startTime      time.Time
	bearerToken    string
	validateBinary bool
}

// ExternalDownloadSpec configures an authenticated or external hub download (e.g. Civitai).
type ExternalDownloadSpec struct {
	TaskID      string
	RepoID      string
	Filename    string
	DownloadURL string
	Engine      string
	BearerToken string
	OnComplete  func(destPath string)
}

// SearchQuery groups parameters for HuggingFace Hub queries.
type SearchQuery struct {
	Query  string
	Page   int
	Limit  int
	Engine string
}

// HFDownloader searches HuggingFace Hub and streams models in pure Go.
type HFDownloader struct {
	mu          sync.RWMutex
	tasks       map[string]*DownloadTask
	modelsDir   string
	openvinoDir string
	loraDir     string
	cfg         config.HuggingFace
	streamHTTP  *http.Client
}

// NewHFDownloader initializes a multi-target Hub downloader.
func NewHFDownloader(modelsDir, openvinoDir, loraDir string, cfg config.HuggingFace) *HFDownloader {
	_ = os.MkdirAll(modelsDir, 0755)
	_ = os.MkdirAll(openvinoDir, 0755)
	if loraDir != "" {
		_ = os.MkdirAll(loraDir, 0755)
	}
	cfg.BaseURL = strings.TrimRight(cmp.Or(cfg.BaseURL, "https://huggingface.co"), "/")
	return &HFDownloader{
		tasks:       map[string]*DownloadTask{},
		modelsDir:   modelsDir,
		openvinoDir: openvinoDir,
		loraDir:     loraDir,
		cfg:         cfg,
		streamHTTP:  &http.Client{Timeout: 0},
	}
}

// Search queries HuggingFace Hub for models matching params.
func (d *HFDownloader) Search(ctx context.Context, params SearchQuery) (*HFSearchResponse, error) {
	params = d.normalizeSearchQuery(params)
	rawModels, err := d.fetchSearchPayload(ctx, d.buildSearchURL(params.Query, params.Engine))
	if err != nil {
		return nil, err
	}
	filtered := d.filterCompatibleModels(rawModels, params.Engine)
	resp := paginateModels(filtered, params)
	if params.Engine != engine.EngineOpenVINO {
		d.populateFileSizes(ctx, resp.Items)
	}
	return resp, nil
}

func (d *HFDownloader) normalizeSearchQuery(q SearchQuery) SearchQuery {
	q.Engine = cmp.Or(q.Engine, engine.EngineIPEX)
	if q.Page < 1 {
		q.Page = 1
	}
	maxLimit := cmp.Or(d.cfg.MaxPageLimit, 50)
	if q.Limit < 1 || q.Limit > maxLimit {
		q.Limit = cmp.Or(d.cfg.DefaultPageLimit, 10)
	}
	return q
}

func (d *HFDownloader) fetchSearchPayload(ctx context.Context, apiURL string) ([]map[string]any, error) {
	var rawModels []map[string]any
	timeout := time.Duration(cmp.Or(d.cfg.APITimeoutSec, 15)) * time.Second
	if err := fetchJSON(ctx, apiURL, timeout, &rawModels); err != nil {
		return nil, fmt.Errorf("searching hub models: %w", err)
	}
	return rawModels, nil
}

func paginateModels(filtered []HFModelItem, q SearchQuery) *HFSearchResponse {
	totalFound := len(filtered)
	totalPages := max((totalFound+q.Limit-1)/q.Limit, 1)
	start := min((q.Page-1)*q.Limit, totalFound)
	end := min(start+q.Limit, totalFound)
	paged := slices.Clone(filtered[start:end])
	if paged == nil {
		paged = []HFModelItem{}
	}
	return &HFSearchResponse{
		Items:      paged,
		Page:       q.Page,
		Limit:      q.Limit,
		TotalFound: totalFound,
		TotalPages: totalPages,
		HasPrev:    q.Page > 1,
		HasNext:    q.Page < totalPages,
		Engine:     q.Engine,
	}
}

func (d *HFDownloader) populateFileSizes(ctx context.Context, items []HFModelItem) {
	var wg sync.WaitGroup
	for i := range items {
		wg.Go(func() {
			d.fillItemFileSizes(ctx, &items[i])
		})
	}
	wg.Wait()
}

func (d *HFDownloader) fillItemFileSizes(ctx context.Context, item *HFModelItem) {
	treeURL := fmt.Sprintf("%s/api/models/%s/tree/main", d.cfg.BaseURL, item.ID)
	timeout := time.Duration(cmp.Or(d.cfg.SizeTimeoutSec, 5)) * time.Second
	var entries []hfTreeEntry
	if err := fetchJSON(ctx, treeURL, timeout, &entries); err != nil {
		return
	}
	sizeMap := buildSizeMapGB(entries)
	for idx := range item.Files {
		if sz, ok := sizeMap[item.Files[idx].Filename]; ok {
			item.Files[idx].SizeGB = sz
		}
	}
}

func buildSizeMapGB(entries []hfTreeEntry) map[string]float64 {
	const bytesPerGB = 1024 * 1024 * 1024
	out := make(map[string]float64, len(entries))
	for _, e := range entries {
		if e.Size > 0 {
			out[e.Path] = math.Round((float64(e.Size)/bytesPerGB)*10) / 10
		}
	}
	return out
}

// ModelInfo fetches model metadata, license, and summary from HuggingFace Hub.
func (d *HFDownloader) ModelInfo(ctx context.Context, repoID string) (*HFModelDetail, error) {
	apiURL := fmt.Sprintf("%s/api/models/%s", d.cfg.BaseURL, repoID)
	timeout := time.Duration(cmp.Or(d.cfg.InfoTimeoutSec, 8)) * time.Second
	var raw map[string]any
	if err := fetchJSON(ctx, apiURL, timeout, &raw); err != nil {
		return nil, fmt.Errorf("fetching model info: %w", err)
	}
	return d.parseModelDetail(repoID, raw), nil
}

func (d *HFDownloader) parseModelDetail(repoID string, raw map[string]any) *HFModelDetail {
	author, name := splitRepoID(repoID)
	downloads, _ := raw["downloads"].(float64)
	likes, _ := raw["likes"].(float64)
	tag, _ := raw["pipeline_tag"].(string)
	summary, _ := raw["description"].(string)
	baseModel, license := extractCardMetadata(raw)

	return &HFModelDetail{
		ID:          repoID,
		Name:        name,
		Author:      author,
		BaseModel:   baseModel,
		License:     license,
		PipelineTag: tag,
		Downloads:   int(downloads),
		Likes:       int(likes),
		Tags:        extractDisplayTags(raw, cmp.Or(d.cfg.MaxTagsDisplay, 8)),
		Summary:     summary,
		HFURL:       fmt.Sprintf("%s/%s", d.cfg.BaseURL, repoID),
	}
}

func extractCardMetadata(raw map[string]any) (baseModel string, license string) {
	cardData, ok := raw["cardData"].(map[string]any)
	if !ok {
		return "", ""
	}
	lic, _ := cardData["license"].(string)
	licName, _ := cardData["license_name"].(string)
	bm, _ := cardData["base_model"].(string)
	return bm, cmp.Or(lic, licName)
}

func extractDisplayTags(raw map[string]any, limit int) []string {
	rawTags, ok := raw["tags"].([]any)
	if !ok {
		return nil
	}
	tags := make([]string, 0, limit)
	for _, t := range rawTags {
		ts, isStr := t.(string)
		if isStr && !strings.HasPrefix(ts, "base_model:") && !strings.HasPrefix(ts, "region:") {
			tags = append(tags, ts)
			if len(tags) >= limit {
				break
			}
		}
	}
	return tags
}

func (d *HFDownloader) buildSearchURL(query, engineType string) string {
	q := strings.TrimSpace(query)
	limit := cmp.Or(d.cfg.MaxPageLimit, 50)
	if engineType == engine.EngineOpenVINO {
		if q == "" {
			return fmt.Sprintf("%s/api/models?author=OpenVINO&filter=text-to-image&sort=downloads&direction=-1&limit=%d&full=true", d.cfg.BaseURL, limit)
		}
		return fmt.Sprintf("%s/api/models?search=%s&filter=text-to-image&limit=%d&full=true", d.cfg.BaseURL, url.QueryEscape("openvino "+q), limit)
	}
	if engineType == engine.EngineLora {
		if q == "" {
			return fmt.Sprintf("%s/api/models?search=sdxl+lora&filter=text-to-image,lora&sort=downloads&direction=-1&limit=%d&full=true", d.cfg.BaseURL, limit)
		}
		return fmt.Sprintf("%s/api/models?search=%s&filter=text-to-image,lora&limit=%d&full=true", d.cfg.BaseURL, url.QueryEscape(q), limit)
	}
	if q == "" {
		return fmt.Sprintf("%s/api/models?search=xl&filter=text-to-image,safetensors&sort=lastModified&direction=-1&limit=%d&full=true", d.cfg.BaseURL, limit)
	}
	return fmt.Sprintf("%s/api/models?search=%s&filter=text-to-image&limit=%d&full=true", d.cfg.BaseURL, url.QueryEscape(q), limit)
}

func (d *HFDownloader) filterCompatibleModels(rawList []map[string]any, engineType string) []HFModelItem {
	seenIDs := map[string]bool{}
	items := []HFModelItem{}

	for _, raw := range rawList {
		id, _ := raw["id"].(string)
		if id == "" || seenIDs[id] || d.isExcludedByTags(raw) {
			continue
		}
		if candidate, ok := d.buildModelCandidate(id, raw, engineType); ok {
			seenIDs[id] = true
			items = append(items, candidate)
		}
	}
	return items
}

func (d *HFDownloader) buildModelCandidate(id string, raw map[string]any, engineType string) (HFModelItem, bool) {
	author, name := splitRepoID(id)
	downloads, _ := raw["downloads"].(float64)
	likes, _ := raw["likes"].(float64)
	lastMod, _ := raw["lastModified"].(string)
	tag, _ := raw["pipeline_tag"].(string)

	base := HFModelItem{
		ID:           id,
		Name:         name,
		Author:       author,
		Downloads:    int(downloads),
		Likes:        int(likes),
		LastModified: lastMod,
		PipelineTag:  tag,
		Engine:       engineType,
	}
	if engineType == engine.EngineOpenVINO {
		return d.attachOpenVINOPackage(base), true
	}
	return d.attachSafetensorsFiles(base, raw, engineType)
}

func (d *HFDownloader) attachOpenVINOPackage(base HFModelItem) HFModelItem {
	installed := d.isOpenVINOInstalled(base.Name)
	base.IsInstalled = installed
	base.Files = []HFModelFile{{
		Filename:    base.Name + " (OpenVINO IR Package)",
		DownloadURL: base.ID,
		SizeGB:      cmp.Or(d.cfg.DefaultOpenVINOSizeGB, 6.5),
		IsInstalled: installed,
	}}
	return base
}

func (d *HFDownloader) attachSafetensorsFiles(base HFModelItem, raw map[string]any, engineType string) (HFModelItem, bool) {
	files := d.extractSafetensorsFiles(base.ID, raw, engineType)
	if len(files) == 0 {
		return HFModelItem{}, false
	}
	base.Files = files
	base.IsInstalled = !slices.ContainsFunc(files, func(f HFModelFile) bool {
		return !f.IsInstalled
	})
	return base, true
}

func (d *HFDownloader) isExcludedByTags(item map[string]any) bool {
	tags, ok := item["tags"].([]any)
	if !ok {
		return false
	}
	for _, t := range tags {
		ts, _ := t.(string)
		if hasCaseInsensitive(d.cfg.ExcludedTags, ts) {
			return true
		}
	}
	return false
}

func (d *HFDownloader) extractSafetensorsFiles(repoID string, item map[string]any, engineType string) []HFModelFile {
	siblings, ok := item["siblings"].([]any)
	if !ok {
		return nil
	}
	isLora := engineType == engine.EngineLora
	files := []HFModelFile{}
	for _, s := range siblings {
		sm, isMap := s.(map[string]any)
		if !isMap {
			continue
		}
		filename, _ := sm["rfilename"].(string)
		if isLora {
			if !strings.HasSuffix(strings.ToLower(filename), ".safetensors") {
				continue
			}
			files = append(files, HFModelFile{
				Filename:    filename,
				DownloadURL: fmt.Sprintf("%s/%s/resolve/main/%s", d.cfg.BaseURL, repoID, filename),
				IsInstalled: d.isLoraInstalled(filepath.Base(filename)),
			})
		} else if isPrimarySafetensorsFile(filename) {
			files = append(files, HFModelFile{
				Filename:    filename,
				DownloadURL: fmt.Sprintf("%s/%s/resolve/main/%s", d.cfg.BaseURL, repoID, filename),
				IsInstalled: d.isFileInstalled(filename),
			})
		}
	}
	return files
}

func isPrimarySafetensorsFile(filename string) bool {
	lower := strings.ToLower(filename)
	return strings.HasSuffix(lower, ".safetensors") &&
		!strings.Contains(filename, "/") &&
		!strings.Contains(lower, "_lora")
}

func (d *HFDownloader) isFileInstalled(filename string) bool {
	_, err := os.Stat(filepath.Join(d.modelsDir, filename))
	return err == nil
}

func (d *HFDownloader) isLoraInstalled(filename string) bool {
	if d.loraDir == "" {
		return false
	}
	_, err := os.Stat(filepath.Join(d.loraDir, filename))
	return err == nil
}

func (d *HFDownloader) isOpenVINOInstalled(repoName string) bool {
	fi, err := os.Stat(filepath.Join(d.openvinoDir, repoName))
	return err == nil && fi.IsDir()
}

func splitRepoID(id string) (author string, name string) {
	if a, n, ok := strings.Cut(id, "/"); ok {
		return a, n
	}
	return "", id
}

func snapshotTask(t *DownloadTask) *DownloadTask {
	copyTask := *t
	copyTask.cancelFunc = nil
	return &copyTask
}

// StartDownload launches an asynchronous model download for IPEX or OpenVINO.
func (d *HFDownloader) StartDownload(repoID, filename, engineType string) (*DownloadTask, error) {
	taskKey := fmt.Sprintf("%s/%s", repoID, filename)
	d.mu.Lock()
	if existing, found := d.tasks[taskKey]; found && existing.Status == "downloading" {
		snap := snapshotTask(existing)
		d.mu.Unlock()
		return snap, nil
	}
	ctx, cancel := context.WithCancel(context.Background())
	task := &DownloadTask{
		ID:         taskKey,
		RepoID:     repoID,
		Filename:   filename,
		Engine:     engineType,
		Status:     "downloading",
		StartTime:  time.Now(),
		cancelFunc: cancel,
	}
	d.tasks[taskKey] = task
	snap := snapshotTask(task)
	d.mu.Unlock()

	if engineType == engine.EngineOpenVINO {
		go d.executeOpenVINODownload(ctx, task)
	} else {
		go d.executeSingleFileDownload(ctx, task)
	}
	return snap, nil
}

// StartExternalDownload launches a tracked download from an external source such as Civitai.
func (d *HFDownloader) StartExternalDownload(extSpec ExternalDownloadSpec) (*DownloadTask, error) {
	taskKey := cmp.Or(extSpec.TaskID, fmt.Sprintf("%s/%s", extSpec.RepoID, extSpec.Filename))
	d.mu.Lock()
	if existing, found := d.tasks[taskKey]; found && existing.Status == "downloading" {
		snap := snapshotTask(existing)
		d.mu.Unlock()
		return snap, nil
	}
	ctx, cancel := context.WithCancel(context.Background())
	task := &DownloadTask{
		ID:         taskKey,
		RepoID:     extSpec.RepoID,
		Filename:   filepath.Base(extSpec.Filename),
		Engine:     cmp.Or(extSpec.Engine, engine.EngineIPEX),
		Status:     "downloading",
		StartTime:  time.Now(),
		cancelFunc: cancel,
	}
	d.tasks[taskKey] = task
	snap := snapshotTask(task)
	d.mu.Unlock()

	go d.executeExternalDownload(ctx, task, extSpec)
	return snap, nil
}

func (d *HFDownloader) executeExternalDownload(ctx context.Context, task *DownloadTask, extSpec ExternalDownloadSpec) {
	targetDir := d.modelsDir
	if task.Engine == engine.EngineLora && d.loraDir != "" {
		targetDir = d.loraDir
	}
	destPath := filepath.Join(targetDir, filepath.Base(task.Filename))
	var downloaded int64
	spec := streamSpec{
		task:           task,
		fileURL:        extSpec.DownloadURL,
		destPath:       destPath,
		downloaded:     &downloaded,
		startTime:      time.Now(),
		bearerToken:    strings.TrimSpace(extSpec.BearerToken),
		validateBinary: true,
	}
	log.Printf("[HUB DOWNLOAD] Starting external download of %s", task.Filename)
	if err := d.streamToFile(ctx, spec, true); err != nil {
		d.handleStreamError(ctx, task, err)
		return
	}
	d.completeTask(task)
	if extSpec.OnComplete != nil {
		extSpec.OnComplete(destPath)
	}
	log.Printf("[HUB DOWNLOAD COMPLETE] %s saved to %s", task.Filename, destPath)
}

func (d *HFDownloader) shouldSkipOpenVINOFile(relPath string) bool {
	lower := strings.ToLower(relPath)
	return slices.ContainsFunc(d.cfg.IgnoredOpenVINOSuffixes, func(suffix string) bool {
		return strings.HasSuffix(lower, strings.ToLower(suffix))
	})
}

func (d *HFDownloader) fetchOpenVINORepoFiles(ctx context.Context, repoID string) ([]hfTreeEntry, int64, error) {
	treeURL := fmt.Sprintf("%s/api/models/%s/tree/main?recursive=true", d.cfg.BaseURL, repoID)
	timeout := time.Duration(cmp.Or(d.cfg.TreeTimeoutSec, 30)) * time.Second
	var entries []hfTreeEntry
	if err := fetchJSON(ctx, treeURL, timeout, &entries); err != nil {
		return nil, 0, fmt.Errorf("fetching repo tree: %w", err)
	}

	files := make([]hfTreeEntry, 0, len(entries))
	var totalBytes int64
	for _, entry := range entries {
		if entry.Type != "file" || entry.Path == "" || d.shouldSkipOpenVINOFile(entry.Path) {
			continue
		}
		files = append(files, entry)
		totalBytes += max(entry.Size, 0)
	}
	return files, totalBytes, nil
}

func (d *HFDownloader) executeOpenVINODownload(ctx context.Context, task *DownloadTask) {
	_, repoName := splitRepoID(task.RepoID)
	destDir := filepath.Join(d.openvinoDir, repoName)
	log.Printf("[HF OPENVINO DOWNLOAD] Starting native Go snapshot download for %s", task.RepoID)

	files, totalBytes, err := d.fetchOpenVINORepoFiles(ctx, task.RepoID)
	if err != nil || len(files) == 0 {
		msg := "no OpenVINO files found in repository"
		if err != nil {
			msg = err.Error()
		}
		d.failTask(task, "", msg)
		return
	}
	d.setTotalBytes(task, totalBytes)
	if err := d.downloadSnapshotFiles(ctx, task, destDir, files); err != nil {
		return
	}
	d.completeTask(task)
	log.Printf("[HF OPENVINO DOWNLOAD COMPLETE] %s saved to %s", task.RepoID, destDir)
}

func (d *HFDownloader) downloadSnapshotFiles(ctx context.Context, task *DownloadTask, destDir string, files []hfTreeEntry) error {
	var downloaded int64
	startTime := time.Now()
	cleanBase := filepath.Clean(destDir) + string(os.PathSeparator)

	for _, f := range files {
		targetPath := filepath.Join(destDir, filepath.FromSlash(f.Path))
		if !strings.HasPrefix(filepath.Clean(targetPath), cleanBase) {
			d.failTask(task, "", "invalid relative path in repository")
			return fmt.Errorf("path traversal rejected: %s", f.Path)
		}
		spec := streamSpec{
			task:       task,
			fileURL:    fmt.Sprintf("%s/%s/resolve/main/%s", d.cfg.BaseURL, task.RepoID, f.Path),
			destPath:   targetPath,
			downloaded: &downloaded,
			startTime:  startTime,
		}
		if err := d.streamToFile(ctx, spec, false); err != nil {
			d.handleStreamError(ctx, task, err)
			return err
		}
	}
	return nil
}

func (d *HFDownloader) executeSingleFileDownload(ctx context.Context, task *DownloadTask) {
	targetDir := d.modelsDir
	if task.Engine == engine.EngineLora && d.loraDir != "" {
		targetDir = d.loraDir
	}
	destPath := filepath.Join(targetDir, filepath.Base(task.Filename))
	var downloaded int64
	spec := streamSpec{
		task:       task,
		fileURL:    fmt.Sprintf("%s/%s/resolve/main/%s", d.cfg.BaseURL, task.RepoID, task.Filename),
		destPath:   destPath,
		downloaded: &downloaded,
		startTime:  time.Now(),
	}
	log.Printf("[HF DOWNLOAD] Starting download of %s", task.Filename)
	if err := d.streamToFile(ctx, spec, true); err != nil {
		d.handleStreamError(ctx, task, err)
		return
	}
	d.completeTask(task)
	if task.Engine == engine.EngineLora && d.loraDir != "" {
		d.registerDownloadedLora(ctx, task)
	}
	log.Printf("[HF DOWNLOAD COMPLETE] %s saved to %s", task.Filename, destPath)
}

func (d *HFDownloader) registerDownloadedLora(ctx context.Context, task *DownloadTask) {
	base := filepath.Base(task.Filename)
	id := strings.TrimSuffix(base, filepath.Ext(base))
	keywords := extractLoraKeywords(task.RepoID, id)
	if detail, err := d.ModelInfo(ctx, task.RepoID); err == nil {
		for _, tag := range detail.Tags {
			cleaned := strings.ToLower(strings.TrimSpace(tag))
			if cleaned != "" && cleaned != "lora" && cleaned != "sdxl" && cleaned != "safetensors" {
				keywords = append(keywords, cleaned)
			}
		}
	}
	_ = NewLoraStore(d.loraDir).RegisterIfMissing(LoraEntry{
		ID:            id,
		Name:          id,
		Filename:      base,
		DefaultWeight: 0.7,
		Keywords:      keywords,
	})
}

func extractLoraKeywords(repoID, id string) []string {
	raw := strings.ToLower(repoID + " " + id)
	parts := strings.FieldsFunc(raw, func(r rune) bool {
		return r == '/' || r == '_' || r == '-' || r == '.' || r == ' '
	})
	seen := map[string]bool{}
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		if len(p) < 3 || p == "lora" || p == "sdxl" || seen[p] {
			continue
		}
		seen[p] = true
		out = append(out, p)
	}
	return out
}

func (d *HFDownloader) streamToFile(ctx context.Context, spec streamSpec, useContentLength bool) error {
	if err := os.MkdirAll(filepath.Dir(spec.destPath), 0755); err != nil {
		return fmt.Errorf("creating destination directory: %w", err)
	}
	resp, err := d.openDownloadStream(ctx, spec)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	if useContentLength && resp.ContentLength > 0 {
		d.setTotalBytes(spec.task, resp.ContentLength)
	}
	return d.copyWithProgress(ctx, resp.Body, spec)
}

func (d *HFDownloader) openDownloadStream(ctx context.Context, spec streamSpec) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, spec.fileURL, nil)
	if err != nil {
		return nil, fmt.Errorf("creating download request: %w", err)
	}
	req.Header.Set("User-Agent", "go-sd/0.1")
	if spec.bearerToken != "" {
		req.Header.Set("Authorization", "Bearer "+spec.bearerToken)
	}
	resp, err := d.streamHTTP.Do(req)
	if err != nil {
		return nil, fmt.Errorf("connecting to hub: %w", err)
	}
	if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
		_ = resp.Body.Close()
		return nil, fmt.Errorf("Civitai API token required or invalid (HTTP %d)", resp.StatusCode)
	}
	if resp.StatusCode != http.StatusOK {
		_ = resp.Body.Close()
		return nil, fmt.Errorf("download host returned status %d", resp.StatusCode)
	}
	if spec.validateBinary && strings.HasPrefix(strings.ToLower(resp.Header.Get("Content-Type")), "text/html") {
		_ = resp.Body.Close()
		return nil, fmt.Errorf("Civitai API token required or invalid (received HTML login page instead of model binary)")
	}
	return resp, nil
}

func (d *HFDownloader) copyWithProgress(ctx context.Context, body io.Reader, spec streamSpec) error {
	tmpPath := spec.destPath + ".tmp"
	out, err := os.Create(tmpPath)
	if err != nil {
		return fmt.Errorf("creating temp file: %w", err)
	}

	bufSize := cmp.Or(d.cfg.StreamBufferKB, 1024) * 1024
	buf := make([]byte, bufSize)
	for {
		if ctx.Err() != nil {
			_ = out.Close()
			_ = os.Remove(tmpPath)
			return ctx.Err()
		}
		done, copyErr := d.readWriteChunk(body, out, buf, spec)
		if copyErr != nil {
			_ = out.Close()
			_ = os.Remove(tmpPath)
			return copyErr
		}
		if done {
			break
		}
	}
	if err := out.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	return os.Rename(tmpPath, spec.destPath)
}

func (d *HFDownloader) readWriteChunk(body io.Reader, out *os.File, buf []byte, spec streamSpec) (bool, error) {
	n, rErr := body.Read(buf)
	if n > 0 {
		if _, wErr := out.Write(buf[:n]); wErr != nil {
			return false, fmt.Errorf("writing chunk: %w", wErr)
		}
		*spec.downloaded += int64(n)
		d.updateTaskProgress(spec.task, *spec.downloaded, spec.startTime)
	}
	if rErr == io.EOF {
		return true, nil
	}
	if rErr != nil {
		return false, fmt.Errorf("reading stream: %w", rErr)
	}
	return false, nil
}

func (d *HFDownloader) setTotalBytes(task *DownloadTask, total int64) {
	d.mu.Lock()
	task.TotalBytes = total
	d.mu.Unlock()
}

func (d *HFDownloader) completeTask(task *DownloadTask) {
	d.mu.Lock()
	task.Status = "completed"
	task.Percentage = 100
	if task.TotalBytes > 0 {
		task.DownloadedBytes = task.TotalBytes
	}
	d.mu.Unlock()
}

func (d *HFDownloader) handleStreamError(ctx context.Context, task *DownloadTask, err error) {
	if ctx.Err() != nil {
		d.failTask(task, "", "download cancelled by user")
		return
	}
	d.failTask(task, "", err.Error())
}

func (d *HFDownloader) updateTaskProgress(task *DownloadTask, downloaded int64, startTime time.Time) {
	d.mu.Lock()
	defer d.mu.Unlock()

	task.DownloadedBytes = downloaded
	if task.TotalBytes > 0 {
		task.Percentage = int((float64(downloaded) / float64(task.TotalBytes)) * 100)
	}
	elapsed := time.Since(startTime).Seconds()
	if elapsed <= 0.5 {
		return
	}
	speed := (float64(downloaded) / (1024 * 1024)) / elapsed
	task.SpeedMBps = math.Round(speed*10) / 10
	if speed > 0 && task.TotalBytes > downloaded {
		remainingMB := float64(task.TotalBytes-downloaded) / (1024 * 1024)
		task.ETASeconds = int(remainingMB / speed)
	}
}

func (d *HFDownloader) failTask(task *DownloadTask, tmpPath, errMsg string) {
	d.mu.Lock()
	task.Status = "error"
	task.Error = errMsg
	d.mu.Unlock()
	if tmpPath != "" {
		_ = os.Remove(tmpPath)
	}
	log.Printf("[HF DOWNLOAD ERROR] %s: %s", task.Filename, errMsg)
}

// CancelDownload aborts an in-progress download task.
func (d *HFDownloader) CancelDownload(taskID string) bool {
	d.mu.Lock()
	defer d.mu.Unlock()

	task, found := d.tasks[taskID]
	if !found || task.Status != "downloading" {
		return false
	}
	if task.cancelFunc != nil {
		task.cancelFunc()
	}
	task.Status = "cancelled"
	return true
}

// Tasks returns a snapshot slice of all active and completed download tasks.
func (d *HFDownloader) Tasks() []*DownloadTask {
	d.mu.RLock()
	defer d.mu.RUnlock()
	out := make([]*DownloadTask, 0, len(d.tasks))
	for _, t := range d.tasks {
		out = append(out, snapshotTask(t))
	}
	return out
}

func fetchJSON(ctx context.Context, targetURL string, timeout time.Duration, dst any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, targetURL, nil)
	if err != nil {
		return err
	}
	client := &http.Client{Timeout: timeout}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("unexpected status %d", resp.StatusCode)
	}
	return json.NewDecoder(resp.Body).Decode(dst)
}
