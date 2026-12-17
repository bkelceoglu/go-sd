package studio_test

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/color"
	"image/jpeg"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/bkelceoglu/go-sd/config"
	"github.com/bkelceoglu/go-sd/engine"
	"github.com/bkelceoglu/go-sd/studio"
)

type recordingMockManager struct {
	lastReq             engine.JobRequest
	styleExisted        bool
	stylePathsExisted   []bool
	subjectExisted      bool
	subjectPathsExisted []bool
	activeEngineName    string
}

func (m *recordingMockManager) LoadModelWithEngine(context.Context, string, string, func(engine.ModelProgress)) error {
	return nil
}

func (m *recordingMockManager) UnloadModel() error { return nil }

func (m *recordingMockManager) UnloadModelWithProgress(context.Context, func(engine.ModelProgress)) error {
	return nil
}

func (m *recordingMockManager) GenerateWithProgress(
	_ context.Context,
	req engine.JobRequest,
	onProgress func(engine.JobProgress),
) (*engine.JobResult, error) {
	m.lastReq = req
	if req.StyleImagePath != "" {
		_, err := os.Stat(req.StyleImagePath)
		m.styleExisted = err == nil
	}
	m.stylePathsExisted = nil
	for _, s := range req.StyleImages {
		_, err := os.Stat(s.Path)
		m.stylePathsExisted = append(m.stylePathsExisted, err == nil)
	}
	if req.SubjectImagePath != "" {
		_, err := os.Stat(req.SubjectImagePath)
		m.subjectExisted = err == nil
	}
	m.subjectPathsExisted = nil
	for _, s := range req.SubjectImages {
		_, err := os.Stat(s.Path)
		m.subjectPathsExisted = append(m.subjectPathsExisted, err == nil)
	}
	if onProgress != nil {
		onProgress(engine.JobProgress{
			ID:           req.ID,
			Status:       "progress",
			Step:         0,
			TotalSteps:   req.Steps,
			Percentage:   4,
			StageMessage: "Loading IP-Adapter...",
		})
	}
	_ = os.MkdirAll(filepath.Dir(req.OutputPath), 0755)
	_ = os.WriteFile(req.OutputPath, []byte("rendered"), 0644)
	return &engine.JobResult{
		ID:             req.ID,
		Status:         "success",
		OutputPath:     req.OutputPath,
		ElapsedSeconds: 1.5,
		Seed:           req.Seed,
		Width:          req.Width,
		Height:         req.Height,
	}, nil
}

func (m *recordingMockManager) Info() (string, string, bool) { return "xpu", "demo.safetensors", true }

func (m *recordingMockManager) ActiveEngine() string {
	if m.activeEngineName != "" {
		return m.activeEngineName
	}
	return engine.EngineIPEX
}

func (m *recordingMockManager) ConfigSnapshot() engine.Config { return engine.Config{Device: "xpu"} }

func (m *recordingMockManager) ScanAvailableModels(string, string) []engine.ModelInfo {
	return []engine.ModelInfo{}
}

func encodeSampleDataURI(t *testing.T) string {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, 64, 96))
	img.Set(10, 10, color.RGBA{R: 200, G: 100, B: 50, A: 255})
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, img, &jpeg.Options{Quality: 85}); err != nil {
		t.Fatal(err)
	}
	return "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
}

func TestHandleGenerate_StagesStyleAndSubjectReferencesAndCleansUp(t *testing.T) {
	rootDir, err := filepath.Abs("..")
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := config.Load(filepath.Join(rootDir, "config", "settings.json"))
	if err != nil {
		t.Fatal(err)
	}

	mockMgr := &recordingMockManager{}
	paths := config.Paths{
		StylesDir:        filepath.Join(rootDir, "styles"),
		WebDir:           filepath.Join(rootDir, "web"),
		OutputDir:        t.TempDir(),
		DateFolderLayout: "02.01.2006",
		SafetensorsDir:   t.TempDir(),
		OpenVINODir:      t.TempDir(),
		IPAdapterDir:     t.TempDir(),
	}

	srv, err := studio.NewServer(studio.ServerDeps{
		Manager:      mockMgr,
		Exporter:     studio.NewExporter(paths.OutputDir, cfg.Export),
		Downloader:   studio.NewHFDownloader(paths.SafetensorsDir, paths.OpenVINODir, paths.LoraDir, cfg.HuggingFace),
		Civitai:      studio.NewCivitaiClient(paths.SafetensorsDir, paths.LoraDir, cfg.Civitai),
		Styles:       studio.NewStyleStore(paths.StylesDir),
		ServerCfg:    cfg.Server,
		PathsCfg:     paths,
		IPAdapterCfg: cfg.IPAdapter,
	})
	if err != nil {
		t.Fatal(err)
	}

	mux := http.NewServeMux()
	srv.RegisterRoutes(mux)
	ts := httptest.NewServer(mux)
	defer ts.Close()

	sampleURI := encodeSampleDataURI(t)
	payload, _ := json.Marshal(studio.GenerationRequest{
		Prompt:           "golden retriever wearing wizard hat",
		PresetID:         "wax_crayon",
		Steps:            15,
		CFGScale:         6.5,
		StyleImageData:   sampleURI,
		StyleStrength:    1.05,
		SubjectImageData: sampleURI,
		SubjectStrength:  0.80,
	})

	resp, err := http.Post(ts.URL+"/api/generate", "application/json", bytes.NewReader(payload))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	sseBody, _ := io.ReadAll(resp.Body)

	if !strings.Contains(string(sseBody), `"status":"complete"`) {
		t.Fatalf("expected SSE stream completion, got: %s", string(sseBody))
	}
	if !mockMgr.styleExisted || !mockMgr.subjectExisted {
		t.Fatalf("expected staged reference files to exist during inference (style=%v subject=%v)", mockMgr.styleExisted, mockMgr.subjectExisted)
	}
	if strings.Contains(mockMgr.lastReq.Prompt, "wax crayon") {
		t.Fatalf("expected preset suffix to be bypassed when StyleImageData is set, got %q", mockMgr.lastReq.Prompt)
	}
	if mockMgr.lastReq.StyleStrength != 1.05 || mockMgr.lastReq.SubjectStrength != 0.80 {
		t.Fatalf("unexpected strengths forwarded: %+v", mockMgr.lastReq)
	}
	if _, err := os.Stat(mockMgr.lastReq.StyleImagePath); !os.IsNotExist(err) {
		t.Fatal("expected staged style temp file to be deleted after generation")
	}
	if _, err := os.Stat(mockMgr.lastReq.SubjectImagePath); !os.IsNotExist(err) {
		t.Fatal("expected staged subject temp file to be deleted after generation")
	}
}

func newReferenceTestServer(t *testing.T, mockMgr studio.EngineSupervisor) *httptest.Server {
	t.Helper()
	rootDir, err := filepath.Abs("..")
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := config.Load(filepath.Join(rootDir, "config", "settings.json"))
	if err != nil {
		t.Fatal(err)
	}
	paths := config.Paths{
		StylesDir:        filepath.Join(rootDir, "styles"),
		WebDir:           filepath.Join(rootDir, "web"),
		OutputDir:        t.TempDir(),
		DateFolderLayout: "02.01.2006",
		SafetensorsDir:   t.TempDir(),
		OpenVINODir:      t.TempDir(),
		IPAdapterDir:     t.TempDir(),
	}
	srv, err := studio.NewServer(studio.ServerDeps{
		Manager:      mockMgr,
		Exporter:     studio.NewExporter(paths.OutputDir, cfg.Export),
		Downloader:   studio.NewHFDownloader(paths.SafetensorsDir, paths.OpenVINODir, paths.LoraDir, cfg.HuggingFace),
		Civitai:      studio.NewCivitaiClient(paths.SafetensorsDir, paths.LoraDir, cfg.Civitai),
		Styles:       studio.NewStyleStore(paths.StylesDir),
		ServerCfg:    cfg.Server,
		PathsCfg:     paths,
		IPAdapterCfg: cfg.IPAdapter,
	})
	if err != nil {
		t.Fatal(err)
	}
	mux := http.NewServeMux()
	srv.RegisterRoutes(mux)
	return httptest.NewServer(mux)
}

func TestHandleGenerate_StagesMultiStyleReferencesAndCleansUp(t *testing.T) {
	mockMgr := &recordingMockManager{}
	ts := newReferenceTestServer(t, mockMgr)
	defer ts.Close()

	sampleURI := encodeSampleDataURI(t)
	payload, _ := json.Marshal(studio.GenerationRequest{
		Prompt:         "fantasy forest guardian",
		PresetID:       "wax_crayon",
		Steps:          15,
		CFGScale:       6.5,
		StyleBlendMode: "fusion",
		StyleStrength:  0.85,
		StyleImages: []studio.StyleImageInput{
			{Data: sampleURI, Weight: 1.0},
			{Data: sampleURI, Weight: 0.6},
			{Data: sampleURI, Weight: 0.3},
		},
	})

	resp, err := http.Post(ts.URL+"/api/generate", "application/json", bytes.NewReader(payload))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	sseBody, _ := io.ReadAll(resp.Body)

	if !strings.Contains(string(sseBody), `"status":"complete"`) {
		t.Fatalf("expected SSE stream completion, got: %s", string(sseBody))
	}
	if len(mockMgr.lastReq.StyleImages) != 3 {
		t.Fatalf("expected 3 staged style images, got %d", len(mockMgr.lastReq.StyleImages))
	}
	for i, existed := range mockMgr.stylePathsExisted {
		if !existed {
			t.Fatalf("expected staged style file %d to exist during generation", i)
		}
	}
	if mockMgr.lastReq.StyleImages[1].Weight != 0.6 || mockMgr.lastReq.StyleImages[2].Weight != 0.3 {
		t.Fatalf("unexpected style weights forwarded: %+v", mockMgr.lastReq.StyleImages)
	}
	if mockMgr.lastReq.StyleBlendMode != "fusion" {
		t.Fatalf("expected StyleBlendMode fusion, got %q", mockMgr.lastReq.StyleBlendMode)
	}
	if strings.Contains(mockMgr.lastReq.Prompt, "wax crayon") {
		t.Fatalf("expected preset suffix to be bypassed with multi-style references, got %q", mockMgr.lastReq.Prompt)
	}
	for i, ref := range mockMgr.lastReq.StyleImages {
		if _, err := os.Stat(ref.Path); !os.IsNotExist(err) {
			t.Fatalf("expected staged style temp file %d (%s) to be cleaned up", i, ref.Path)
		}
	}
}

func TestHandleGenerate_RejectsExcessStyleReferences(t *testing.T) {
	mockMgr := &recordingMockManager{}
	ts := newReferenceTestServer(t, mockMgr)
	defer ts.Close()

	sampleURI := encodeSampleDataURI(t)
	payload, _ := json.Marshal(studio.GenerationRequest{
		Prompt: "excess style test",
		StyleImages: []studio.StyleImageInput{
			{Data: sampleURI, Weight: 1.0},
			{Data: sampleURI, Weight: 0.8},
			{Data: sampleURI, Weight: 0.6},
			{Data: sampleURI, Weight: 0.4},
			{Data: sampleURI, Weight: 0.2},
		},
	})

	resp, err := http.Post(ts.URL+"/api/generate", "application/json", bytes.NewReader(payload))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	sseBody, _ := io.ReadAll(resp.Body)

	if !strings.Contains(string(sseBody), `"status":"error"`) || !strings.Contains(string(sseBody), "max 4") {
		t.Fatalf("expected max style error in SSE response, got: %s", string(sseBody))
	}
}

func TestHandleGenerate_StagesMultiSubjectReferencesAndCleansUp(t *testing.T) {
	mockMgr := &recordingMockManager{}
	ts := newReferenceTestServer(t, mockMgr)
	defer ts.Close()

	sampleURI := encodeSampleDataURI(t)
	payload, _ := json.Marshal(studio.GenerationRequest{
		Prompt: "knight and puppy beside an apple",
		Steps:  15,
		SubjectImages: []studio.SubjectImageInput{
			{Data: sampleURI, Strength: 0.90, Role: "face", Region: "left"},
			{Data: sampleURI, Strength: 0.75, Role: "object", Region: "right"},
			{Data: sampleURI, Strength: 0.65, Role: "auto", Region: "top_right"},
		},
	})

	resp, err := http.Post(ts.URL+"/api/generate", "application/json", bytes.NewReader(payload))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	sseBody, _ := io.ReadAll(resp.Body)

	if !strings.Contains(string(sseBody), `"status":"complete"`) {
		t.Fatalf("expected SSE stream completion, got: %s", string(sseBody))
	}
	if len(mockMgr.lastReq.SubjectImages) != 3 {
		t.Fatalf("expected 3 staged subject images, got %d", len(mockMgr.lastReq.SubjectImages))
	}
	for i, existed := range mockMgr.subjectPathsExisted {
		if !existed {
			t.Fatalf("expected staged subject file %d to exist during generation", i)
		}
	}
	if mockMgr.lastReq.SubjectImages[0].Role != "face" || mockMgr.lastReq.SubjectImages[0].Region != "left" {
		t.Fatalf("unexpected first subject metadata: %+v", mockMgr.lastReq.SubjectImages[0])
	}
	if mockMgr.lastReq.SubjectImages[1].Role != "object" || mockMgr.lastReq.SubjectImages[1].Strength != 0.75 {
		t.Fatalf("unexpected second subject metadata: %+v", mockMgr.lastReq.SubjectImages[1])
	}
	if mockMgr.lastReq.FGModelFile != "u2netp.onnx" {
		t.Fatalf("expected FGModelFile u2netp.onnx, got %q", mockMgr.lastReq.FGModelFile)
	}
	for i, ref := range mockMgr.lastReq.SubjectImages {
		if _, err := os.Stat(ref.Path); !os.IsNotExist(err) {
			t.Fatalf("expected staged subject temp file %d (%s) to be cleaned up", i, ref.Path)
		}
	}
}

func TestHandleGenerate_RejectsExcessSubjectReferences(t *testing.T) {
	mockMgr := &recordingMockManager{}
	ts := newReferenceTestServer(t, mockMgr)
	defer ts.Close()

	sampleURI := encodeSampleDataURI(t)
	subjects := make([]studio.SubjectImageInput, 6)
	for i := range subjects {
		subjects[i] = studio.SubjectImageInput{Data: sampleURI, Strength: 0.75}
	}
	payload, _ := json.Marshal(studio.GenerationRequest{
		Prompt:        "excess subject test",
		SubjectImages: subjects,
	})

	resp, err := http.Post(ts.URL+"/api/generate", "application/json", bytes.NewReader(payload))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	sseBody, _ := io.ReadAll(resp.Body)

	if !strings.Contains(string(sseBody), `"status":"error"`) || !strings.Contains(string(sseBody), "max 5") {
		t.Fatalf("expected max subject error in SSE response, got: %s", string(sseBody))
	}
}

func TestHandleReferenceConfig_ReturnsExternalizedLimitsAndCost(t *testing.T) {
	mockMgr := &recordingMockManager{}
	ts := newReferenceTestServer(t, mockMgr)
	defer ts.Close()

	resp, err := http.Get(ts.URL + "/api/reference-config")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected HTTP 200, got %d", resp.StatusCode)
	}

	var cfg studio.ReferenceConfigResponse
	if err := json.NewDecoder(resp.Body).Decode(&cfg); err != nil {
		t.Fatalf("decode response failed: %v", err)
	}
	if cfg.MaxStyleImages != 4 || cfg.MaxSubjectImages != 5 {
		t.Fatalf("unexpected max limits: style=%d subject=%d", cfg.MaxStyleImages, cfg.MaxSubjectImages)
	}
	if cfg.DefaultStyleBlendMode != "balanced" {
		t.Fatalf("expected balanced default blend mode, got %q", cfg.DefaultStyleBlendMode)
	}
	if cfg.Cost.ConfirmMultiplier != 1.45 || cfg.Cost.ConfirmMinImages != 3 {
		t.Fatalf("unexpected cost thresholds: %+v", cfg.Cost)
	}
	if cfg.DefaultDPI != 72 || len(cfg.DPIOptions) != 4 || len(cfg.CanvasPresets) != 8 {
		t.Fatalf("unexpected canvas/DPI config: dpi=%d opts=%d presets=%d", cfg.DefaultDPI, len(cfg.DPIOptions), len(cfg.CanvasPresets))
	}
}

func TestHandleGenerate_SnapsCustomDimensionsAndForwardsDPI(t *testing.T) {
	mockMgr := &recordingMockManager{}
	ts := newReferenceTestServer(t, mockMgr)
	defer ts.Close()

	payload, _ := json.Marshal(studio.GenerationRequest{
		Prompt: "custom print poster",
		Width:  1030,
		Height: 775,
		DPI:    300,
		Steps:  15,
	})

	resp, err := http.Post(ts.URL+"/api/generate", "application/json", bytes.NewReader(payload))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	sseBody, _ := io.ReadAll(resp.Body)

	if !strings.Contains(string(sseBody), `"status":"complete"`) {
		t.Fatalf("expected SSE stream completion, got: %s", string(sseBody))
	}
	if mockMgr.lastReq.Width != 1024 || mockMgr.lastReq.Height != 768 {
		t.Fatalf("expected snapped dimensions 1024x768, got %dx%d", mockMgr.lastReq.Width, mockMgr.lastReq.Height)
	}
	if mockMgr.lastReq.DPI != 300 {
		t.Fatalf("expected DPI 300 forwarded, got %d", mockMgr.lastReq.DPI)
	}
}
