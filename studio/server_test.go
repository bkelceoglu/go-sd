package studio_test

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"

	"github.com/bkelceoglu/go-sd/config"
	"github.com/bkelceoglu/go-sd/engine"
	"github.com/bkelceoglu/go-sd/studio"
)

func TestServer_PresetsAndStatusEndpoints(t *testing.T) {
	rootDir, err := filepath.Abs("..")
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := config.Load(filepath.Join(rootDir, "config", "settings.json"))
	if err != nil {
		t.Fatalf("loading settings.json failed: %v", err)
	}

	paths := config.Paths{
		StylesDir:      filepath.Join(rootDir, "styles"),
		WebDir:         filepath.Join(rootDir, "web"),
		OutputDir:      t.TempDir(),
		SafetensorsDir: t.TempDir(),
		OpenVINODir:    t.TempDir(),
	}
	mgr := engine.New(engine.Config{
		SafetensorsDir: paths.SafetensorsDir,
		OpenVINODir:    paths.OpenVINODir,
		Device:         cfg.Engine.DefaultDevice,
	})

	srv, err := studio.NewServer(studio.ServerDeps{
		Manager:    mgr,
		Exporter:   studio.NewExporter(paths.OutputDir, cfg.Export),
		Downloader: studio.NewHFDownloader(paths.SafetensorsDir, paths.OpenVINODir, cfg.HuggingFace),
		Styles:     studio.NewStyleStore(paths.StylesDir),
		ServerCfg:  cfg.Server,
		PathsCfg:   paths,
	})
	if err != nil {
		t.Fatalf("initializing server failed: %v", err)
	}

	mux := http.NewServeMux()
	srv.RegisterRoutes(mux)
	ts := httptest.NewServer(mux)
	defer ts.Close()

	verifyPresetsEndpoint(t, ts.URL+"/api/presets")
	verifyStatusEndpoint(t, ts.URL+"/api/status")
}

func verifyPresetsEndpoint(t *testing.T, url string) {
	t.Helper()
	resp, err := http.Get(url)
	if err != nil {
		t.Fatalf("GET /api/presets failed: %v", err)
	}
	defer resp.Body.Close()

	var presets []studio.StylePreset
	if err := json.NewDecoder(resp.Body).Decode(&presets); err != nil {
		t.Fatalf("decoding presets failed: %v", err)
	}
	if len(presets) != 17 {
		t.Fatalf("expected 17 externalized presets, got %d", len(presets))
	}
}

func verifyStatusEndpoint(t *testing.T, url string) {
	t.Helper()
	resp, err := http.Get(url)
	if err != nil {
		t.Fatalf("GET /api/status failed: %v", err)
	}
	defer resp.Body.Close()

	var status studio.SystemStatus
	if err := json.NewDecoder(resp.Body).Decode(&status); err != nil {
		t.Fatalf("decoding status failed: %v", err)
	}
	if status.Ready {
		t.Fatal("expected standby status Ready=false on boot")
	}
	if status.AvailableModels == nil {
		t.Fatal("expected non-nil AvailableModels slice in JSON")
	}
}
