package studio

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"html/template"
	_ "image/jpeg"
	_ "image/png"
	"log"
	"math/rand/v2"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/bkelceoglu/go-sd/config"
	"github.com/bkelceoglu/go-sd/engine"
)

type batchRunSpec struct {
	req        GenerationRequest
	refs       stagedReferences
	dateFolder string
	targetDir  string
	index      int
	batchTotal int
	sendEvent  func(any)
}

// Server coordinates HTTP routing, HTML template rendering, and Studio APIs.
type Server struct {
	manager       EngineSupervisor
	exporter      *Exporter
	downloader    *HFDownloader
	civitai       *CivitaiClient
	styles        *StyleStore
	negatives     *NegativeStore
	loras         *LoraStore
	serverCfg     config.Server
	pathsCfg      config.Paths
	ipAdapterCfg  config.IPAdapter
	controlNetCfg config.ControlNet
	tmpl          *template.Template
}

// NewServer initializes a Studio HTTP server from externalized dependencies.
func NewServer(deps ServerDeps) (*Server, error) {
	tmpl, err := parseTemplates(deps.PathsCfg.WebDir)
	if err != nil {
		return nil, err
	}
	cnCfg := deps.ControlNetCfg
	if len(cnCfg.Models) == 0 {
		cnCfg = config.DefaultControlNet()
	}
	return &Server{
		manager:       deps.Manager,
		exporter:      deps.Exporter,
		downloader:    deps.Downloader,
		civitai:       deps.Civitai,
		styles:        deps.Styles,
		negatives:     deps.Negatives,
		loras:         deps.Loras,
		serverCfg:     deps.ServerCfg,
		pathsCfg:      deps.PathsCfg,
		ipAdapterCfg:  deps.IPAdapterCfg,
		controlNetCfg: cnCfg,
		tmpl:          tmpl,
	}, nil
}

func parseTemplates(webDir string) (*template.Template, error) {
	compPattern := filepath.Join(webDir, "templates", "components", "*.html")
	tmpl, err := template.ParseGlob(compPattern)
	if err != nil {
		return nil, fmt.Errorf("parsing template components: %w", err)
	}
	tmplPath := filepath.Join(webDir, "templates", "layout.html")
	tmpl, err = tmpl.ParseFiles(tmplPath)
	if err != nil {
		return nil, fmt.Errorf("parsing layout template: %w", err)
	}
	return tmpl, nil
}

// RegisterRoutes attaches all studio API and asset routes to mux.
func (s *Server) RegisterRoutes(mux *http.ServeMux) {
	s.registerSystemRoutes(mux)
	s.registerHubRoutes(mux)
	s.registerAssetRoutes(mux)
}

func (s *Server) registerSystemRoutes(mux *http.ServeMux) {
	mux.HandleFunc("GET /", s.handleIndex)
	mux.HandleFunc("GET /api/status", s.handleStatus)
	mux.HandleFunc("GET /api/models", s.handleModelsList)
	mux.HandleFunc("POST /api/model/load", s.handleModelLoad)
	mux.HandleFunc("POST /api/model/unload", s.handleModelUnload)
	mux.HandleFunc("GET /api/presets", s.handlePresets)
	mux.HandleFunc("GET /api/reference-config", s.handleReferenceConfig)
	mux.HandleFunc("POST /api/styles/analyze", s.handleStyleAnalyze)
	mux.HandleFunc("POST /api/styles", s.handleStyleSave)
	mux.HandleFunc("GET /api/negatives", s.handleNegatives)
	mux.HandleFunc("GET /api/loras", s.handleLoras)
	mux.HandleFunc("GET /api/gallery", s.handleGallery)
	mux.HandleFunc("POST /api/gallery/delete", s.handleGalleryDelete)
	mux.HandleFunc("DELETE /api/gallery", s.handleGalleryDelete)
	mux.HandleFunc("POST /api/generate", s.handleGenerate)
	mux.HandleFunc("POST /api/edit", s.handleEdit)
	mux.HandleFunc("GET /api/edit/config", s.handleEditConfig)
	mux.HandleFunc("POST /api/edit/upload", s.handleEditUpload)
	mux.HandleFunc("GET /api/edit/history", s.handleEditHistory)
	mux.HandleFunc("POST /api/export", s.handleExport)
}

func (s *Server) registerHubRoutes(mux *http.ServeMux) {
	mux.HandleFunc("GET /api/hf/search", s.handleHFSearch)
	mux.HandleFunc("POST /api/hf/download", s.handleHFDownload)
	mux.HandleFunc("GET /api/hf/download/status", s.handleHFDownloadStatus)
	mux.HandleFunc("POST /api/hf/download/cancel", s.handleHFDownloadCancel)
	mux.HandleFunc("GET /api/hf/model/info", s.handleHFModelInfo)
	mux.HandleFunc("GET /api/civitai/search", s.handleCivitaiSearch)
	mux.HandleFunc("POST /api/civitai/download", s.handleCivitaiDownload)
}

func (s *Server) registerAssetRoutes(mux *http.ServeMux) {
	staticDir := filepath.Join(s.pathsCfg.WebDir, "static")
	fileServer := http.StripPrefix("/static/", http.FileServer(http.Dir(staticDir)))
	mux.HandleFunc("GET /static/", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-cache, no-store, must-revalidate")
		fileServer.ServeHTTP(w, r)
	})
	mux.Handle("GET /output/", http.StripPrefix("/output/", http.FileServer(http.Dir(s.pathsCfg.OutputDir))))
}

func (s *Server) handleIndex(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-cache, no-store, must-revalidate")

	if liveTmpl, err := parseTemplates(s.pathsCfg.WebDir); err == nil {
		_ = liveTmpl.ExecuteTemplate(w, "layout.html", nil)
		return
	}
	_ = s.tmpl.ExecuteTemplate(w, "layout.html", nil)
}

func (s *Server) handleStatus(w http.ResponseWriter, _ *http.Request) {
	dev, model, ready := s.manager.Info()
	cfg := s.manager.ConfigSnapshot()
	activeEngine := s.manager.ActiveEngine()
	available := s.manager.ScanAvailableModels(s.pathsCfg.SafetensorsDir, activeEngine)

	statusMsg := "Ready for inference"
	if !ready {
		statusMsg = "Standby / Model Unloaded"
		dev = cmp.Or(dev, standbyDeviceLabel(activeEngine, cfg))
		model = cmp.Or(model, defaultModelLabel(cfg.ModelPath, available))
	}

	writeJSON(w, http.StatusOK, SystemStatus{
		Ready:           ready,
		Device:          dev,
		Model:           filepath.Base(model),
		StatusMsg:       statusMsg,
		ActiveEngine:    activeEngine,
		AvailableModels: available,
	})
}

func standbyDeviceLabel(activeEngine string, cfg engine.Config) string {
	if activeEngine == engine.EngineOpenVINO {
		return fmt.Sprintf("OpenVINO (%s)", cfg.OpenVINODevice)
	}
	return cfg.Device
}

func defaultModelLabel(configuredPath string, available []engine.ModelInfo) string {
	if configuredPath != "" {
		return filepath.Base(configuredPath)
	}
	if len(available) > 0 {
		return available[0].Filename
	}
	return "No Model Loaded"
}

func (s *Server) handleModelsList(w http.ResponseWriter, r *http.Request) {
	filter := cmp.Or(r.URL.Query().Get("engine"), s.manager.ActiveEngine())
	models := s.manager.ScanAvailableModels(s.pathsCfg.SafetensorsDir, filter)
	writeJSON(w, http.StatusOK, models)
}

func (s *Server) handleModelLoad(w http.ResponseWriter, r *http.Request) {
	var req ModelLoadRequest
	_ = json.NewDecoder(r.Body).Decode(&req)

	sendEvent := startSSEStream(w)
	engineType := cmp.Or(req.Engine, s.manager.ActiveEngine())
	targetModel := s.resolveLoadModelPath(req.ModelPath, engineType)
	if targetModel == "" {
		sendEvent(engine.ModelProgress{
			Status:  "error",
			Message: "No model found on disk; please download or place a model first",
			Error:   "no model available",
		})
		return
	}

	s.streamModelLoad(r.Context(), targetModel, engineType, sendEvent)
}

func (s *Server) resolveLoadModelPath(requestedPath, engineType string) string {
	if requestedPath != "" {
		return requestedPath
	}
	if cfgPath := s.manager.ConfigSnapshot().ModelPath; cfgPath != "" && engineType != engine.EngineOpenVINO {
		if _, err := os.Stat(cfgPath); err == nil {
			return cfgPath
		}
	}
	candidates := s.manager.ScanAvailableModels(s.pathsCfg.SafetensorsDir, engineType)
	if len(candidates) > 0 {
		return candidates[0].Path
	}
	return ""
}

func (s *Server) streamModelLoad(ctx context.Context, targetModel, engineType string, sendEvent func(any)) {
	sendEvent(engine.ModelProgress{
		Status:     "loading",
		Percentage: 10,
		Message:    fmt.Sprintf("Preparing %s runtime...", strings.ToUpper(engineType)),
		Model:      filepath.Base(targetModel),
		Engine:     engineType,
	})
	err := s.manager.LoadModelWithEngine(ctx, targetModel, engineType, func(prog engine.ModelProgress) {
		sendEvent(prog)
	})
	if err != nil {
		log.Printf("[STUDIO ERROR] Model load failed: %v", err)
		sendEvent(engine.ModelProgress{
			Status:  "error",
			Message: "Model load failed: " + err.Error(),
			Error:   err.Error(),
		})
	}
}

func (s *Server) handleModelUnload(w http.ResponseWriter, r *http.Request) {
	isStream := strings.Contains(r.Header.Get("Accept"), "text/event-stream") || r.URL.Query().Get("stream") == "true"
	if isStream {
		s.streamModelUnload(r.Context(), w)
		return
	}
	if err := s.manager.UnloadModel(); err != nil {
		log.Printf("[STUDIO ERROR] Model unload failed: %v", err)
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"success": true,
		"status":  "unloaded",
		"message": "Model unloaded and accelerator memory released",
	})
}

func (s *Server) streamModelUnload(ctx context.Context, w http.ResponseWriter) {
	sendEvent := startSSEStream(w)
	err := s.manager.UnloadModelWithProgress(ctx, func(prog engine.ModelProgress) {
		sendEvent(prog)
	})
	if err != nil {
		log.Printf("[STUDIO ERROR] Model unload failed: %v", err)
		sendEvent(engine.ModelProgress{
			Status:  "error",
			Message: "Model unload failed: " + err.Error(),
			Error:   err.Error(),
		})
	}
}

func (s *Server) handlePresets(w http.ResponseWriter, _ *http.Request) {
	presets, err := s.styles.Presets()
	if err != nil {
		log.Printf("[STUDIO ERROR] Loading style presets failed: %v", err)
		writeError(w, http.StatusInternalServerError, "failed to load style presets")
		return
	}
	writeJSON(w, http.StatusOK, presets)
}

func (s *Server) handleReferenceConfig(w http.ResponseWriter, _ *http.Request) {
	c := s.ipAdapterCfg.Cost
	defServer := config.Default().Server
	canvasPresets := s.serverCfg.CanvasPresets
	if len(canvasPresets) == 0 {
		canvasPresets = defServer.CanvasPresets
	}
	dpiOptions := s.serverCfg.DPIOptions
	if len(dpiOptions) == 0 {
		dpiOptions = defServer.DPIOptions
	}
	resp := ReferenceConfigResponse{
		MaxStyleImages:         cmp.Or(s.ipAdapterCfg.MaxStyleImages, 4),
		MaxSubjectImages:       cmp.Or(s.ipAdapterCfg.MaxSubjectImages, 5),
		DefaultStyleBlendMode:  normalizeStyleBlendMode(s.ipAdapterCfg.DefaultStyleBlendMode, "balanced"),
		DefaultStyleStrength:   cmp.Or(s.ipAdapterCfg.DefaultStyleStrength, 0.9),
		DefaultSubjectStrength: cmp.Or(s.ipAdapterCfg.DefaultSubjectStrength, 0.75),
		CanvasPresets:          canvasPresets,
		DefaultDPI:             cmp.Or(s.serverCfg.DefaultDPI, defServer.DefaultDPI, 72),
		DPIOptions:             dpiOptions,
		Cost: config.ReferenceCost{
			EncoderRAMGB:         cmp.Or(c.EncoderRAMGB, 2.5),
			SlotRAMGB:            cmp.Or(c.SlotRAMGB, 0.35),
			PerStyleBalancedMult: cmp.Or(c.PerStyleBalancedMult, 0.03),
			PerStyleFusionMult:   cmp.Or(c.PerStyleFusionMult, 0.07),
			BaseSubjectMult:      cmp.Or(c.BaseSubjectMult, 0.15),
			PerMaskedSubjectMult: cmp.Or(c.PerMaskedSubjectMult, 0.18),
			HiresMult:            cmp.Or(c.HiresMult, 1.45),
			DetailerMult:         cmp.Or(c.DetailerMult, 1.15),
			ConfirmMultiplier:    cmp.Or(c.ConfirmMultiplier, 1.45),
			ConfirmMinImages:     cmp.Or(c.ConfirmMinImages, 3),
		},
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) handleNegatives(w http.ResponseWriter, _ *http.Request) {
	presets, err := s.negatives.Presets()
	if err != nil {
		log.Printf("[STUDIO ERROR] Loading negative presets failed: %v", err)
		writeError(w, http.StatusInternalServerError, "failed to load negative presets")
		return
	}
	writeJSON(w, http.StatusOK, presets)
}

func (s *Server) handleLoras(w http.ResponseWriter, _ *http.Request) {
	loras, err := s.loras.List()
	if err != nil {
		log.Printf("[STUDIO ERROR] Listing LoRA models failed: %v", err)
		writeError(w, http.StatusInternalServerError, "failed to list LoRA models")
		return
	}
	writeJSON(w, http.StatusOK, loras)
}

func (s *Server) handleGallery(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, s.scanAllGalleryImages())
}

func (s *Server) handleGalleryDelete(w http.ResponseWriter, r *http.Request) {
	var req DeleteGalleryRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil || len(req.Filenames) == 0 {
		writeError(w, http.StatusBadRequest, "filenames list is required")
		return
	}
	deleted := s.deleteImagesSafely(req.Filenames)
	writeJSON(w, http.StatusOK, map[string]any{
		"success":       true,
		"deleted_count": deleted,
	})
}

func (s *Server) handleGenerate(w http.ResponseWriter, r *http.Request) {
	maxImages := cmp.Or(s.ipAdapterCfg.MaxStyleImages, 4) + cmp.Or(s.ipAdapterCfg.MaxSubjectImages, 5) + 1
	maxBody := int64(cmp.Or(s.ipAdapterCfg.MaxUploadMB, 15)*maxImages) * 1024 * 1024
	r.Body = http.MaxBytesReader(w, r.Body, maxBody)

	var req GenerationRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid generation request payload")
		return
	}
	sendEvent := startSSEStream(w)
	if hasReferenceImages(req) && s.manager.ActiveEngine() == engine.EngineOpenVINO {
		sendEvent(map[string]any{
			"status": "error",
			"error":  "Reference Style & Subject images require the PyTorch (IPEX / CUDA / CPU) engine. Please switch Inference Engine to IPEX.",
		})
		return
	}
	refs, cleanup, err := stageReferenceImages(req, s.ipAdapterCfg)
	if err != nil {
		sendEvent(map[string]any{"status": "error", "error": err.Error()})
		return
	}
	defer cleanup()

	dateFolder, targetDir, err := s.todayDateFolder()
	if err != nil {
		sendEvent(map[string]any{"status": "error", "error": "creating date output folder failed"})
		return
	}
	s.executeBatchStream(r.Context(), req, refs, dateFolder, targetDir, sendEvent)
}

func (s *Server) clampBatchCount(requested int) int {
	maxBatch := cmp.Or(s.serverCfg.MaxBatchCount, 8)
	return min(max(requested, 1), maxBatch)
}

func (s *Server) executeBatchStream(
	ctx context.Context,
	req GenerationRequest,
	refs stagedReferences,
	dateFolder string,
	targetDir string,
	sendEvent func(any),
) {
	batchCount := s.clampBatchCount(req.BatchCount)
	pause := time.Duration(cmp.Or(s.serverCfg.BatchPauseMs, 300)) * time.Millisecond
	for idx := range batchCount {
		spec := batchRunSpec{
			req:        req,
			refs:       refs,
			dateFolder: dateFolder,
			targetDir:  targetDir,
			index:      idx,
			batchTotal: batchCount,
			sendEvent:  sendEvent,
		}
		img, err := s.generateBatchItem(ctx, spec)
		if err != nil {
			log.Printf("[STUDIO ERROR] Generation failed: %v", err)
			sendEvent(map[string]any{"status": "error", "error": err.Error()})
			return
		}
		sendEvent(map[string]any{
			"status":       "complete",
			"image":        img,
			"batch_index":  idx + 1,
			"batch_total":  batchCount,
			"is_batch_end": idx == batchCount-1,
		})
		if idx < batchCount-1 {
			time.Sleep(pause)
		}
	}
}

func (s *Server) generateBatchItem(ctx context.Context, spec batchRunSpec) (*GeneratedImage, error) {
	expandedPrompt := ExpandWildcards(spec.req.Prompt)
	hasStyleRef := len(spec.refs.styleRefs) > 0 || spec.refs.stylePath != ""
	finalPos, finalNeg := s.composePrompts(expandedPrompt, spec.req.PresetID, spec.req.NegativePrompt, hasStyleRef)
	seed := s.resolveSeed(spec.req.Seed, spec.index)
	baseName := fmt.Sprintf("img_%d_%d.jpg", time.Now().UnixNano()/1000, spec.index+1)

	jobReq := s.buildJobRequest(spec, finalPos, finalNeg, expandedPrompt, hasStyleRef, seed, filepath.Join(spec.targetDir, baseName))
	res, err := s.manager.GenerateWithProgress(ctx, jobReq, func(prog engine.JobProgress) {
		spec.sendEvent(map[string]any{
			"status":        prog.Status,
			"step":          prog.Step,
			"total_steps":   prog.TotalSteps,
			"percentage":    prog.Percentage,
			"preview":       prog.Preview,
			"stage_message": prog.StageMessage,
			"batch_index":   spec.index + 1,
			"batch_total":   spec.batchTotal,
			"prompt":        expandedPrompt,
		})
	})
	if err != nil {
		return nil, fmt.Errorf("rendering item %d: %w", spec.index+1, err)
	}
	relSlash := path.Join(spec.dateFolder, baseName)
	return buildGeneratedImage(res, relSlash, spec.dateFolder, expandedPrompt, jobReq), nil
}

func (s *Server) composePrompts(expandedPrompt, presetID, userNegative string, hasStyleRef bool) (positive string, negative string) {
	effectivePreset := presetID
	if hasStyleRef {
		effectivePreset = "raw_custom"
	}
	pos, neg := s.styles.BuildPrompt(expandedPrompt, effectivePreset)
	if hasStyleRef {
		pos = strings.TrimSpace(expandedPrompt)
	}
	if strings.TrimSpace(userNegative) != "" && neg != "" {
		neg = fmt.Sprintf("%s, %s", strings.TrimSpace(userNegative), neg)
	} else if strings.TrimSpace(userNegative) != "" {
		neg = strings.TrimSpace(userNegative)
	}
	return pos, neg
}

func (s *Server) resolveSeed(requested int64, batchIndex int) int64 {
	if requested <= 0 {
		maxSeed := cmp.Or(s.serverCfg.MaxRandomSeed, int64(2147483647))
		return rand.Int64N(maxSeed)
	}
	return requested + int64(batchIndex)
}

func snapDimension(requested, fallback int) int {
	val := min(max(cmp.Or(requested, fallback, 1024), 512), 2048)
	return (val / 8) * 8
}

func clampDPI(requested, fallback int) int {
	return min(max(cmp.Or(requested, fallback, 72), 72), 1200)
}

func (s *Server) buildJobRequest(spec batchRunSpec, pos, neg, expandedPrompt string, hasStyleRef bool, seed int64, outPath string) engine.JobRequest {
	req := spec.req
	effectivePresetID := req.PresetID
	if hasStyleRef {
		effectivePresetID = ""
	}
	loraPath, loraWeight, triggerWords := s.loras.Resolve(req.LoraID, effectivePresetID, expandedPrompt, req.LoraWeight)
	if triggerWords != "" && !strings.Contains(strings.ToLower(pos), strings.ToLower(triggerWords)) {
		pos = fmt.Sprintf("%s, %s", pos, triggerWords)
	}
	return engine.JobRequest{
		ID:               fmt.Sprintf("job_%d", time.Now().UnixNano()),
		Prompt:           pos,
		NegativePrompt:   neg,
		Width:            snapDimension(req.Width, s.serverCfg.DefaultWidth),
		Height:           snapDimension(req.Height, s.serverCfg.DefaultHeight),
		DPI:              clampDPI(req.DPI, s.serverCfg.DefaultDPI),
		Steps:            cmp.Or(req.Steps, 20),
		CFGScale:         cmp.Or(req.CFGScale, 6.0),
		Seed:             seed,
		Scheduler:        req.Scheduler,
		HiresEnabled:     req.HiresEnabled,
		HiresScale:       req.HiresScale,
		HiresDenoise:     req.HiresDenoise,
		HiresSteps:       req.HiresSteps,
		LoraPath:         loraPath,
		LoraWeight:       loraWeight,
		DetailerEnabled:  req.DetailerEnabled,
		DetailerMode:     req.DetailerMode,
		DetailerDenoise:  req.DetailerDenoise,
		OutputPath:       outPath,
		StyleImagePath:   spec.refs.stylePath,
		StyleImages:      spec.refs.styleRefs,
		StyleStrength:    cmp.Or(req.StyleStrength, s.ipAdapterCfg.DefaultStyleStrength, 0.9),
		StyleBlendMode:   normalizeStyleBlendMode(req.StyleBlendMode, s.ipAdapterCfg.DefaultStyleBlendMode),
		SubjectImagePath: spec.refs.subjectPath,
		SubjectImages:    spec.refs.subjectRefs,
		SubjectStrength:  cmp.Or(req.SubjectStrength, s.ipAdapterCfg.DefaultSubjectStrength, 0.75),
		StyleLayoutRatio: cmp.Or(s.ipAdapterCfg.StyleLayoutRatio, 0.45),
		FGModelRepo:      s.ipAdapterCfg.FGModelRepo,
		FGModelFile:      s.ipAdapterCfg.FGModelFile,
		IPRepoID:         s.ipAdapterCfg.RepoID,
		IPSubfolder:      s.ipAdapterCfg.Subfolder,
		IPWeightName:     s.ipAdapterCfg.WeightName,
		IPFaceWeightName: s.ipAdapterCfg.FaceWeightName,
		IPEncoderFolder:  s.ipAdapterCfg.ImageEncoderFolder,
		IPCacheDir:       s.pathsCfg.IPAdapterDir,
	}
}

func buildGeneratedImage(res *engine.JobResult, relSlash, dateFolder, prompt string, req engine.JobRequest) *GeneratedImage {
	return &GeneratedImage{
		ID:             res.ID,
		Filename:       relSlash,
		DateFolder:     dateFolder,
		URL:            "/output/" + relSlash,
		Prompt:         prompt,
		NegativePrompt: req.NegativePrompt,
		Seed:           cmp.Or(res.Seed, req.Seed),
		Width:          cmp.Or(res.Width, req.Width),
		Height:         cmp.Or(res.Height, req.Height),
		Steps:          req.Steps,
		CFGScale:       req.CFGScale,
		ElapsedSeconds: res.ElapsedSeconds,
		CreatedAt:      time.Now(),
	}
}

func (s *Server) handleExport(w http.ResponseWriter, r *http.Request) {
	var req ExportRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil || len(req.SelectedFiles) == 0 {
		writeError(w, http.StatusBadRequest, "valid export request with selected_files is required")
		return
	}
	req.SelectedFiles = s.resolveExistingImagePaths(req.SelectedFiles)
	if len(req.SelectedFiles) == 0 {
		writeError(w, http.StatusBadRequest, "none of the selected files exist on disk")
		return
	}
	result, err := s.exporter.Export(req)
	if err != nil {
		log.Printf("[STUDIO ERROR] Export failed: %v", err)
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, result)
}

func (s *Server) handleHFSearch(w http.ResponseWriter, r *http.Request) {
	page, _ := strconv.Atoi(r.URL.Query().Get("page"))
	limit, _ := strconv.Atoi(r.URL.Query().Get("limit"))
	params := SearchQuery{
		Query:  r.URL.Query().Get("q"),
		Page:   page,
		Limit:  limit,
		Engine: cmp.Or(r.URL.Query().Get("engine"), s.manager.ActiveEngine()),
	}
	res, err := s.downloader.Search(r.Context(), params)
	if err != nil {
		log.Printf("[STUDIO ERROR] Hub search failed: %v", err)
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleHFDownload(w http.ResponseWriter, r *http.Request) {
	var req struct {
		RepoID   string `json:"repo_id"`
		Filename string `json:"filename"`
		Engine   string `json:"engine"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.RepoID == "" || req.Filename == "" {
		writeError(w, http.StatusBadRequest, "repo_id and filename are required")
		return
	}
	engineType := cmp.Or(req.Engine, s.manager.ActiveEngine())
	if engineType != engine.EngineOpenVINO && !strings.HasSuffix(strings.ToLower(req.Filename), ".safetensors") {
		writeError(w, http.StatusBadRequest, "only .safetensors files can be downloaded for IPEX/LoRA")
		return
	}
	task, err := s.downloader.StartDownload(req.RepoID, req.Filename, engineType)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusAccepted, task)
}

func (s *Server) handleHFDownloadStatus(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, s.downloader.Tasks())
}

func (s *Server) handleHFDownloadCancel(w http.ResponseWriter, r *http.Request) {
	var req struct {
		TaskID string `json:"task_id"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid json payload")
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"cancelled": s.downloader.CancelDownload(req.TaskID)})
}

func (s *Server) handleHFModelInfo(w http.ResponseWriter, r *http.Request) {
	id := strings.TrimSpace(r.URL.Query().Get("id"))
	if id == "" {
		writeError(w, http.StatusBadRequest, "model id is required")
		return
	}
	info, err := s.downloader.ModelInfo(r.Context(), id)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, info)
}

func isImageFile(name string) bool {
	switch strings.ToLower(filepath.Ext(name)) {
	case ".jpg", ".jpeg", ".png", ".webp":
		return true
	default:
		return false
	}
}

func startSSEStream(w http.ResponseWriter) func(any) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	flusher, hasFlusher := w.(http.Flusher)

	return func(data any) {
		b, err := json.Marshal(data)
		if err != nil {
			return
		}
		_, _ = fmt.Fprintf(w, "data: %s\n\n", b)
		if hasFlusher {
			flusher.Flush()
		}
	}
}

func writeJSON(w http.ResponseWriter, status int, data any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(data)
}

func writeError(w http.ResponseWriter, status int, message string) {
	writeJSON(w, status, map[string]string{"error": message})
}
