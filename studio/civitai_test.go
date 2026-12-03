package studio_test

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/bkelceoglu/go-sd/config"
	"github.com/bkelceoglu/go-sd/engine"
	"github.com/bkelceoglu/go-sd/studio"
)

func TestCivitaiSearch_SanitizesNSFWKeywordAndSelectsSDXLSafetensors(t *testing.T) {
	var seenQuery, seenNSFW, seenAuth string
	mockHub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenQuery = r.URL.Query().Get("query")
		seenNSFW = r.URL.Query().Get("nsfw")
		seenAuth = r.Header.Get("Authorization")
		_, _ = w.Write([]byte(`{
			"items": [
				{
					"id": 573152,
					"name": "LUSTIFY!",
					"type": "Checkpoint",
					"nsfw": true,
					"tags": ["photorealistic", "sdxl"],
					"creator": {"username": "coyotte"},
					"stats": {"downloadCount": 450000, "thumbsUpCount": 12000},
					"modelVersions": [
						{
							"id": 9001,
							"name": "v10-krea",
							"baseModel": "Krea 2",
							"trainedWords": [],
							"files": [{"name": "lustify-krea.safetensors", "type": "Model", "primary": true, "sizeKB": 12000000, "downloadUrl": "https://example.com/krea.safetensors"}]
						},
						{
							"id": 8002,
							"name": "v5-sdxl",
							"baseModel": "SDXL 1.0",
							"trainedWords": ["lustify style"],
							"files": [
								{"name": "training_data.zip", "type": "Training Data", "primary": false, "sizeKB": 50000, "downloadUrl": "https://example.com/data.zip"},
								{"name": "lustifySDXL.safetensors", "type": "Model", "primary": true, "sizeKB": 6775431, "downloadUrl": "https://example.com/lustifySDXL.safetensors"}
							]
						}
					]
				}
			],
			"metadata": {"nextCursor": "cursor_2"}
		}`))
	}))
	defer mockHub.Close()

	client := studio.NewCivitaiClient(t.TempDir(), t.TempDir(), config.Civitai{
		BaseURL:          mockHub.URL,
		APITimeoutSec:    5,
		DefaultPageLimit: 10,
	})

	res, err := client.Search(context.Background(), studio.CivitaiSearchQuery{
		Query:     "lustify nsfw",
		Type:      "Checkpoint",
		BaseModel: "SDXL 1.0",
		NSFW:      false,
	}, "secret-test-token")
	if err != nil {
		t.Fatalf("Search failed: %v", err)
	}
	if seenQuery != "lustify" || seenNSFW != "true" || seenAuth != "Bearer secret-test-token" {
		t.Fatalf("unexpected upstream request: query=%q nsfw=%q auth=%q", seenQuery, seenNSFW, seenAuth)
	}
	if res.Notice == "" || !res.HasNext || res.NextCursor != "cursor_2" {
		t.Fatalf("unexpected metadata/notice: %+v", res)
	}
	if len(res.Items) != 1 || len(res.Items[0].Files) != 1 {
		t.Fatalf("expected 1 item with 1 SDXL safetensors file, got %+v", res.Items)
	}
	file := res.Items[0].Files[0]
	if file.Filename != "lustifySDXL.safetensors" || !file.IsSDXL || len(file.TrainedWords) != 1 {
		t.Fatalf("expected SDXL version selected over Krea 2 and zip excluded, got %+v", file)
	}
}

func TestCivitaiDownload_RejectsHTMLAndRegistersLoraCatalog(t *testing.T) {
	mockCDN := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/html-login":
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			_, _ = w.Write([]byte("<html><body>Sign in</body></html>"))
		case "/good-lora":
			w.Header().Set("Content-Type", "application/octet-stream")
			_, _ = w.Write([]byte("SAFETENSORS_MOCK_PAYLOAD"))
		default:
			http.NotFound(w, r)
		}
	}))
	defer mockCDN.Close()

	rootDir, err := filepath.Abs("..")
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := config.Load(filepath.Join(rootDir, "config", "settings.json"))
	if err != nil {
		t.Fatal(err)
	}
	loraDir := t.TempDir()
	paths := config.Paths{
		StylesDir:        filepath.Join(rootDir, "styles"),
		NegativesDir:     filepath.Join(rootDir, "negatives"),
		WebDir:           filepath.Join(rootDir, "web"),
		OutputDir:        t.TempDir(),
		DateFolderLayout: "02.01.2006",
		SafetensorsDir:   t.TempDir(),
		OpenVINODir:      t.TempDir(),
		LoraDir:          loraDir,
	}
	mgr := engine.New(engine.Config{SafetensorsDir: paths.SafetensorsDir, OpenVINODir: paths.OpenVINODir, Device: "cpu"})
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
		t.Fatal(err)
	}
	mux := http.NewServeMux()
	srv.RegisterRoutes(mux)
	ts := httptest.NewServer(mux)
	defer ts.Close()

	// 1. HTML login response should fail task with token guidance
	htmlReq := `{"model_id":1,"version_id":1,"name":"Gated","filename":"gated.safetensors","download_url":"` + mockCDN.URL + `/html-login","target_type":"LORA"}`
	resp, err := http.Post(ts.URL+"/api/civitai/download", "application/json", strings.NewReader(htmlReq))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()

	// 2. Valid binary LoRA download succeeds and registers trainedWords into catalog.json
	goodReq := `{"model_id":2,"version_id":2,"name":"Silk Skin XL","filename":"silk_skin_xl.safetensors","download_url":"` + mockCDN.URL + `/good-lora","target_type":"LORA","trained_words":["silk skin","pores"],"tags":["skin"]}`
	resp2, err := http.Post(ts.URL+"/api/civitai/download", "application/json", strings.NewReader(goodReq))
	if err != nil {
		t.Fatal(err)
	}
	resp2.Body.Close()
	if resp2.StatusCode != http.StatusAccepted {
		t.Fatalf("POST /api/civitai/download status = %d, want 202", resp2.StatusCode)
	}

	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		stResp, err := http.Get(ts.URL + "/api/hf/download/status")
		if err != nil {
			t.Fatal(err)
		}
		var tasks []studio.DownloadTask
		_ = json.NewDecoder(stResp.Body).Decode(&tasks)
		stResp.Body.Close()

		var gatedErr, goodDone bool
		for _, task := range tasks {
			if task.Filename == "gated.safetensors" && task.Status == "error" && strings.Contains(task.Error, "token") {
				gatedErr = true
			}
			if task.Filename == "silk_skin_xl.safetensors" && task.Status == "completed" {
				goodDone = true
			}
		}
		if gatedErr && goodDone {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}

	if _, err := os.Stat(filepath.Join(loraDir, "silk_skin_xl.safetensors")); err != nil {
		t.Fatalf("expected downloaded LoRA on disk: %v", err)
	}
	loras, err := studio.NewLoraStore(loraDir).List()
	if err != nil || len(loras) != 1 || loras[0].TriggerWords != "silk skin, pores" {
		t.Fatalf("expected LoRA registered in catalog with trainedWords, got err=%v loras=%+v", err, loras)
	}
}
