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
	lastReq          engine.JobRequest
	styleExisted     bool
	subjectExisted   bool
	activeEngineName string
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
	if req.SubjectImagePath != "" {
		_, err := os.Stat(req.SubjectImagePath)
		m.subjectExisted = err == nil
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
