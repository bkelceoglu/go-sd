package studio_test

import (
	"bytes"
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

func TestServer_PresetsStatusAndDateFolderGallery(t *testing.T) {
	ts, outDir := setupTestStudioServer(t)
	defer ts.Close()

	verifyIndexTabs(t, ts.URL+"/")
	verifyPresetsEndpoint(t, ts.URL+"/api/presets")
	verifyNegativesEndpoint(t, ts.URL+"/api/negatives")
	verifyLorasEndpoint(t, ts.URL+"/api/loras")
	verifyStatusEndpoint(t, ts.URL+"/api/status")
	verifyDateFolderLifecycle(t, ts.URL, outDir)
}

func setupTestStudioServer(t *testing.T) (*httptest.Server, string) {
	t.Helper()
	rootDir, err := filepath.Abs("..")
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := config.Load(filepath.Join(rootDir, "config", "settings.json"))
	if err != nil {
		t.Fatalf("loading settings.json failed: %v", err)
	}
	cfg.Export.DescriptionTemplatePath = filepath.Join(rootDir, cfg.Export.DescriptionTemplatePath)
	cfg.Export.LicenseTemplatePath = filepath.Join(rootDir, cfg.Export.LicenseTemplatePath)

	outDir := t.TempDir()
	loraDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(loraDir, "sample_test_lora.safetensors"), []byte("lora"), 0644); err != nil {
		t.Fatal(err)
	}
	paths := config.Paths{
		StylesDir:        filepath.Join(rootDir, "styles"),
		NegativesDir:     filepath.Join(rootDir, "negatives"),
		WebDir:           filepath.Join(rootDir, "web"),
		OutputDir:        outDir,
		DateFolderLayout: "02.01.2006",
		SafetensorsDir:   t.TempDir(),
		OpenVINODir:      t.TempDir(),
		LoraDir:          loraDir,
	}
	mgr := engine.New(engine.Config{
		SafetensorsDir: paths.SafetensorsDir,
		OpenVINODir:    paths.OpenVINODir,
		Device:         cfg.Engine.DefaultDevice,
	})
	srv, err := studio.NewServer(studio.ServerDeps{
		Manager:    mgr,
		Exporter:   studio.NewExporter(paths.OutputDir, cfg.Export),
		Downloader: studio.NewHFDownloader(paths.SafetensorsDir, paths.OpenVINODir, paths.LoraDir, cfg.HuggingFace),
		Civitai:    studio.NewCivitaiClient(paths.SafetensorsDir, paths.LoraDir, cfg.Civitai),
		Styles:     studio.NewStyleStore(paths.StylesDir),
		Negatives:  studio.NewNegativeStore(paths.NegativesDir),
		Loras:      studio.NewLoraStore(paths.LoraDir),
		ServerCfg:  cfg.Server,
		PathsCfg:   paths,
	})
	if err != nil {
		t.Fatalf("initializing server failed: %v", err)
	}
	mux := http.NewServeMux()
	srv.RegisterRoutes(mux)
	return httptest.NewServer(mux), outDir
}

func verifyIndexTabs(t *testing.T, url string) {
	t.Helper()
	resp, err := http.Get(url)
	if err != nil {
		t.Fatalf("GET / failed: %v", err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	html := string(body)
	if !strings.Contains(html, "centerTabSession") || !strings.Contains(html, "centerTabGallery") {
		t.Fatal("expected centerTabSession and centerTabGallery in rendered HTML")
	}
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
	if len(presets) < 19 {
		t.Fatalf("expected at least 19 externalized presets, got %d", len(presets))
	}
}

func verifyNegativesEndpoint(t *testing.T, url string) {
	t.Helper()
	resp, err := http.Get(url)
	if err != nil {
		t.Fatalf("GET /api/negatives failed: %v", err)
	}
	defer resp.Body.Close()
	var presets []studio.NegativePreset
	if err := json.NewDecoder(resp.Body).Decode(&presets); err != nil {
		t.Fatalf("decoding negative presets failed: %v", err)
	}
	if len(presets) < 6 {
		t.Fatalf("expected at least 6 externalized negative presets, got %d", len(presets))
	}
}

func verifyLorasEndpoint(t *testing.T, url string) {
	t.Helper()
	resp, err := http.Get(url)
	if err != nil {
		t.Fatalf("GET /api/loras failed: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /api/loras status = %d, want 200", resp.StatusCode)
	}
	var loras []studio.LoraEntry
	if err := json.NewDecoder(resp.Body).Decode(&loras); err != nil {
		t.Fatalf("decoding loras failed: %v", err)
	}
	if len(loras) != 1 || loras[0].Filename != "sample_test_lora.safetensors" {
		t.Fatalf("unexpected loras payload: %+v", loras)
	}
}

func TestServer_SaveCustomStyleEndpoint(t *testing.T) {
	rootDir, err := filepath.Abs("..")
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := config.Load(filepath.Join(rootDir, "config", "settings.json"))
	if err != nil {
		t.Fatal(err)
	}
	stylesDir := t.TempDir()
	paths := config.Paths{
		StylesDir:        stylesDir,
		NegativesDir:     filepath.Join(rootDir, "negatives"),
		WebDir:           filepath.Join(rootDir, "web"),
		OutputDir:        t.TempDir(),
		DateFolderLayout: "02.01.2006",
		SafetensorsDir:   t.TempDir(),
		OpenVINODir:      t.TempDir(),
		LoraDir:          t.TempDir(),
	}
	mgr := engine.New(engine.Config{SafetensorsDir: paths.SafetensorsDir, OpenVINODir: paths.OpenVINODir, Device: "cpu"})
	srv, err := studio.NewServer(studio.ServerDeps{
		Manager:    mgr,
		Exporter:   studio.NewExporter(paths.OutputDir, cfg.Export),
		Downloader: studio.NewHFDownloader(paths.SafetensorsDir, paths.OpenVINODir, paths.LoraDir, cfg.HuggingFace),
		Civitai:    studio.NewCivitaiClient(paths.SafetensorsDir, paths.LoraDir, cfg.Civitai),
		Styles:     studio.NewStyleStore(stylesDir),
		Negatives:  studio.NewNegativeStore(paths.NegativesDir),
		Loras:      studio.NewLoraStore(paths.LoraDir),
		ServerCfg:  cfg.Server,
		PathsCfg:   paths,
	})
	if err != nil {
		t.Fatal(err)
	}
	mux := http.NewServeMux()
	srv.RegisterRoutes(mux)
	ts := httptest.NewServer(mux)
	defer ts.Close()

	payload := `{"id":"my_custom_cinematic","name":"My Cinematic","positive_suffix":"anamorphic film still","negative_prompt":"anime"}`
	resp, err := http.Post(ts.URL+"/api/styles", "application/json", strings.NewReader(payload))
	if err != nil {
		t.Fatalf("POST /api/styles failed: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusCreated {
		t.Fatalf("POST /api/styles status = %d, want 201", resp.StatusCode)
	}

	getResp, err := http.Get(ts.URL + "/api/presets")
	if err != nil {
		t.Fatal(err)
	}
	defer getResp.Body.Close()
	var presets []studio.StylePreset
	if err := json.NewDecoder(getResp.Body).Decode(&presets); err != nil {
		t.Fatal(err)
	}
	if len(presets) != 1 || presets[0].ID != "my_custom_cinematic" {
		t.Fatalf("expected saved custom style in GET /api/presets, got %+v", presets)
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
}

func verifyDateFolderLifecycle(t *testing.T, baseURL, outDir string) {
	t.Helper()
	writeSampleJPEG(t, filepath.Join(outDir, "30.11.2026", "img_today.jpg"), 512, 768)
	writeSampleJPEG(t, filepath.Join(outDir, "29.11.2026", "img_yesterday.jpg"), 1024, 1024)
	writeSampleJPEG(t, filepath.Join(outDir, "bundles", "bundle_1", "cover_mockup.jpg"), 200, 200)

	items := fetchGalleryItems(t, baseURL+"/api/gallery")
	if len(items) != 2 {
		t.Fatalf("expected 2 gallery images (ignoring bundles/), got %d: %+v", len(items), items)
	}

	verifyExportDateImage(t, baseURL+"/api/export", "30.11.2026/img_today.jpg")
	verifyDeleteCleansEmptyDateFolder(t, baseURL+"/api/gallery/delete", outDir, "29.11.2026/img_yesterday.jpg")
}

func writeSampleJPEG(t *testing.T, path string, w, h int) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		t.Fatal(err)
	}
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	img.Set(0, 0, color.RGBA{R: 120, G: 80, B: 200, A: 255})
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := jpeg.Encode(f, img, &jpeg.Options{Quality: 80}); err != nil {
		t.Fatal(err)
	}
}

func fetchGalleryItems(t *testing.T, url string) []studio.GeneratedImage {
	t.Helper()
	resp, err := http.Get(url)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var items []studio.GeneratedImage
	if err := json.NewDecoder(resp.Body).Decode(&items); err != nil {
		t.Fatal(err)
	}
	return items
}

func verifyExportDateImage(t *testing.T, url, relFile string) {
	t.Helper()
	body, _ := json.Marshal(studio.ExportRequest{
		Platform:      "etsy",
		Title:         "Test Set",
		SelectedFiles: []string{relFile},
		Price:         9.99,
	})
	resp, err := http.Post(url, "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected export 200 OK, got %d", resp.StatusCode)
	}
}

func verifyDeleteCleansEmptyDateFolder(t *testing.T, url, outDir, relFile string) {
	t.Helper()
	body, _ := json.Marshal(studio.DeleteGalleryRequest{
		Filenames: []string{relFile, "bundles/bundle_1/cover_mockup.jpg", "../outside.jpg"},
	})
	resp, err := http.Post(url, "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()

	var res map[string]any
	_ = json.NewDecoder(resp.Body).Decode(&res)
	if int(res["deleted_count"].(float64)) != 1 {
		t.Fatalf("expected deleted_count=1 (rejecting bundles/ and ../), got %+v", res)
	}
	if _, err := os.Stat(filepath.Join(outDir, "29.11.2026")); !os.IsNotExist(err) {
		t.Fatal("expected empty 29.11.2026 folder to be removed after deleting last image")
	}
}
