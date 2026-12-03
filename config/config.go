package config

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

// Settings aggregates all externalized runtime configuration sections.
type Settings struct {
	Server      Server      `json:"server"`
	Paths       Paths       `json:"paths"`
	Engine      Engine      `json:"engine"`
	IPAdapter   IPAdapter   `json:"ip_adapter"`
	HuggingFace HuggingFace `json:"huggingface"`
	Civitai     Civitai     `json:"civitai"`
	Export      Export      `json:"export"`
}

// Server defines HTTP listener and batch generation limits.
type Server struct {
	Port               int   `json:"port"`
	ShutdownTimeoutSec int   `json:"shutdown_timeout_sec"`
	MaxBatchCount      int   `json:"max_batch_count"`
	BatchPauseMs       int   `json:"batch_pause_ms"`
	DefaultWidth       int   `json:"default_width"`
	DefaultHeight      int   `json:"default_height"`
	MaxRandomSeed      int64 `json:"max_random_seed"`
}

// Paths defines configurable workspace directories and worker scripts.
type Paths struct {
	StylesDir           string `json:"styles_dir"`
	NegativesDir        string `json:"negatives_dir"`
	WebDir              string `json:"web_dir"`
	OutputDir           string `json:"output_dir"`
	DateFolderLayout    string `json:"date_folder_layout"`
	SafetensorsDir      string `json:"safetensors_dir"`
	OpenVINODir         string `json:"openvino_dir"`
	IPAdapterDir        string `json:"ip_adapter_dir"`
	LoraDir             string `json:"lora_dir"`
	StyleAnalyzerScript string `json:"style_analyzer_script"`
	StyleTaxonomyPath   string `json:"style_taxonomy_path"`
	StyleCacheDir       string `json:"style_cache_dir"`
	WorkerScript        string `json:"worker_script"`
	OpenVINOWorker      string `json:"openvino_worker"`
}

// Engine defines inference backend defaults and lifecycle timeouts.
type Engine struct {
	DefaultEngine         string `json:"default_engine"`
	DefaultDevice         string `json:"default_device"`
	DefaultOpenVINODevice string `json:"default_openvino_device"`
	DefaultModel          string `json:"default_model"`
	LoadTimeoutSec        int    `json:"load_timeout_sec"`
	UnloadTimeoutMs       int    `json:"unload_timeout_ms"`
	KillTimeoutMs         int    `json:"kill_timeout_ms"`
}

// IPAdapter defines externalized model coordinates and strength defaults for style/subject conditioning.
type IPAdapter struct {
	RepoID                 string  `json:"repo_id"`
	Subfolder              string  `json:"subfolder"`
	WeightName             string  `json:"weight_name"`
	FaceWeightName         string  `json:"face_weight_name"`
	ImageEncoderFolder     string  `json:"image_encoder_folder"`
	DefaultStyleStrength   float64 `json:"default_style_strength"`
	DefaultSubjectStrength float64 `json:"default_subject_strength"`
	StyleLayoutRatio       float64 `json:"style_layout_ratio"`
	MaxUploadMB            int     `json:"max_upload_mb"`
}

// HuggingFace defines Hub API endpoints, pagination limits, and filters.
type HuggingFace struct {
	BaseURL                 string   `json:"base_url"`
	APITimeoutSec           int      `json:"api_timeout_sec"`
	TreeTimeoutSec          int      `json:"tree_timeout_sec"`
	InfoTimeoutSec          int      `json:"info_timeout_sec"`
	SizeTimeoutSec          int      `json:"size_timeout_sec"`
	DefaultPageLimit        int      `json:"default_page_limit"`
	MaxPageLimit            int      `json:"max_page_limit"`
	MaxTagsDisplay          int      `json:"max_tags_display"`
	StreamBufferKB          int      `json:"stream_buffer_kb"`
	DefaultOpenVINOSizeGB   float64  `json:"default_openvino_size_gb"`
	ExcludedTags            []string `json:"excluded_tags"`
	IgnoredOpenVINOSuffixes []string `json:"ignored_openvino_suffixes"`
}

// Civitai defines Civitai REST API settings and defaults.
type Civitai struct {
	BaseURL          string `json:"base_url"`
	APITimeoutSec    int    `json:"api_timeout_sec"`
	DefaultPageLimit int    `json:"default_page_limit"`
}

// Export defines digital storefront packaging parameters and template paths.
type Export struct {
	MaxTags                 int      `json:"max_tags"`
	DefaultTags             []string `json:"default_tags"`
	SquareCoverSize         int      `json:"square_cover_size"`
	WideCoverWidth          int      `json:"wide_cover_width"`
	WideCoverHeight         int      `json:"wide_cover_height"`
	JPEGQuality             int      `json:"jpeg_quality"`
	DescriptionTemplatePath string   `json:"description_template_path"`
	LicenseTemplatePath     string   `json:"license_template_path"`
	EtsyQuantity            string   `json:"etsy_quantity"`
	EtsyMaterials           string   `json:"etsy_materials"`
	EtsyWhoMade             string   `json:"etsy_who_made"`
	EtsyIsSupply            string   `json:"etsy_is_supply"`
	EtsyWhenMade            string   `json:"etsy_when_made"`
}

// Default returns fallback configuration values when a config file is absent or partial.
func Default() Settings {
	return Settings{
		Server:      defaultServer(),
		Paths:       defaultPaths(),
		Engine:      defaultEngine(),
		IPAdapter:   defaultIPAdapter(),
		HuggingFace: defaultHuggingFace(),
		Civitai:     defaultCivitai(),
		Export:      defaultExport(),
	}
}

// Load reads JSON settings from disk and merges them over fallback defaults.
func Load(configPath string) (Settings, error) {
	cfg := Default()
	if configPath == "" {
		return cfg, nil
	}
	raw, err := os.ReadFile(configPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return cfg, nil
		}
		return cfg, fmt.Errorf("reading config %s: %w", configPath, err)
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return cfg, fmt.Errorf("parsing config %s: %w", configPath, err)
	}
	applyFallbacks(&cfg)
	return cfg, nil
}

// ResolvePath joins relative paths to rootDir while leaving absolute paths untouched.
func ResolvePath(rootDir, target string) string {
	if target == "" || filepath.IsAbs(target) {
		return target
	}
	return filepath.Join(rootDir, target)
}

func defaultServer() Server {
	return Server{
		Port:               8080,
		ShutdownTimeoutSec: 5,
		MaxBatchCount:      8,
		BatchPauseMs:       300,
		DefaultWidth:       1024,
		DefaultHeight:      1024,
		MaxRandomSeed:      2147483647,
	}
}

func defaultPaths() Paths {
	return Paths{
		StylesDir:           "styles",
		NegativesDir:        "negatives",
		WebDir:              "web",
		OutputDir:           "output",
		DateFolderLayout:    "02.01.2006",
		SafetensorsDir:      filepath.Join("models", "Stable-diffusion"),
		OpenVINODir:         filepath.Join("models", "OpenVINO"),
		IPAdapterDir:        filepath.Join("models", "IP-Adapter"),
		LoraDir:             filepath.Join("models", "Lora"),
		StyleAnalyzerScript: filepath.Join("engine", "style_analyzer.py"),
		StyleTaxonomyPath:   filepath.Join("config", "style_taxonomy.json"),
		StyleCacheDir:       filepath.Join("models", "Style-Analyzer"),
		WorkerScript:        filepath.Join("engine", "worker.py"),
		OpenVINOWorker:      filepath.Join("engine", "openvino_worker.py"),
	}
}

func defaultIPAdapter() IPAdapter {
	return IPAdapter{
		RepoID:                 "h94/IP-Adapter",
		Subfolder:              "sdxl_models",
		WeightName:             "ip-adapter-plus_sdxl_vit-h.safetensors",
		FaceWeightName:         "ip-adapter-plus-face_sdxl_vit-h.safetensors",
		ImageEncoderFolder:     "models/image_encoder",
		DefaultStyleStrength:   0.9,
		DefaultSubjectStrength: 0.75,
		StyleLayoutRatio:       0.45,
		MaxUploadMB:            15,
	}
}

func defaultEngine() Engine {
	return Engine{
		DefaultEngine:         "ipex",
		DefaultDevice:         "xpu",
		DefaultOpenVINODevice: "GPU",
		LoadTimeoutSec:        120,
		UnloadTimeoutMs:       1500,
		KillTimeoutMs:         2000,
	}
}

func defaultHuggingFace() HuggingFace {
	return HuggingFace{
		BaseURL:                 "https://huggingface.co",
		APITimeoutSec:           15,
		TreeTimeoutSec:          30,
		InfoTimeoutSec:          8,
		SizeTimeoutSec:          5,
		DefaultPageLimit:        10,
		MaxPageLimit:            50,
		MaxTagsDisplay:          8,
		StreamBufferKB:          1024,
		DefaultOpenVINOSizeGB:   6.5,
		ExcludedTags:            []string{"controlnet", "text-to-speech"},
		IgnoredOpenVINOSuffixes: []string{".pt", ".bin.tmp", ".onnx"},
	}
}

func defaultExport() Export {
	return Export{
		MaxTags:                 13,
		DefaultTags:             []string{"digital clipart", "commercial license", "instant download"},
		SquareCoverSize:         2000,
		WideCoverWidth:          1920,
		WideCoverHeight:         1080,
		JPEGQuality:             92,
		DescriptionTemplatePath: filepath.Join("config", "description_template.md"),
		LicenseTemplatePath:     filepath.Join("config", "license_template.txt"),
		EtsyQuantity:            "999",
		EtsyMaterials:           "Digital File, High Res JPG, Instant Download",
		EtsyWhoMade:             "i_did",
		EtsyIsSupply:            "true",
		EtsyWhenMade:            "2020_2026",
	}
}

func applyFallbacks(cfg *Settings) {
	def := Default()
	cfg.Server.Port = cmp.Or(cfg.Server.Port, def.Server.Port)
	cfg.Server.ShutdownTimeoutSec = cmp.Or(cfg.Server.ShutdownTimeoutSec, def.Server.ShutdownTimeoutSec)
	cfg.Server.MaxBatchCount = cmp.Or(cfg.Server.MaxBatchCount, def.Server.MaxBatchCount)
	cfg.Server.DefaultWidth = cmp.Or(cfg.Server.DefaultWidth, def.Server.DefaultWidth)
	cfg.Server.DefaultHeight = cmp.Or(cfg.Server.DefaultHeight, def.Server.DefaultHeight)
	cfg.Server.MaxRandomSeed = cmp.Or(cfg.Server.MaxRandomSeed, def.Server.MaxRandomSeed)
	cfg.Paths.StylesDir = cmp.Or(cfg.Paths.StylesDir, def.Paths.StylesDir)
	cfg.Paths.NegativesDir = cmp.Or(cfg.Paths.NegativesDir, def.Paths.NegativesDir)
	cfg.Paths.WebDir = cmp.Or(cfg.Paths.WebDir, def.Paths.WebDir)
	cfg.Paths.OutputDir = cmp.Or(cfg.Paths.OutputDir, def.Paths.OutputDir)
	cfg.Paths.DateFolderLayout = cmp.Or(cfg.Paths.DateFolderLayout, def.Paths.DateFolderLayout)
	cfg.Paths.SafetensorsDir = cmp.Or(cfg.Paths.SafetensorsDir, def.Paths.SafetensorsDir)
	cfg.Paths.OpenVINODir = cmp.Or(cfg.Paths.OpenVINODir, def.Paths.OpenVINODir)
	cfg.Paths.IPAdapterDir = cmp.Or(cfg.Paths.IPAdapterDir, def.Paths.IPAdapterDir)
	cfg.Paths.LoraDir = cmp.Or(cfg.Paths.LoraDir, def.Paths.LoraDir)
	cfg.Paths.StyleAnalyzerScript = cmp.Or(cfg.Paths.StyleAnalyzerScript, def.Paths.StyleAnalyzerScript)
	cfg.Paths.StyleTaxonomyPath = cmp.Or(cfg.Paths.StyleTaxonomyPath, def.Paths.StyleTaxonomyPath)
	cfg.Paths.StyleCacheDir = cmp.Or(cfg.Paths.StyleCacheDir, def.Paths.StyleCacheDir)
	cfg.IPAdapter.RepoID = cmp.Or(cfg.IPAdapter.RepoID, def.IPAdapter.RepoID)
	cfg.IPAdapter.Subfolder = cmp.Or(cfg.IPAdapter.Subfolder, def.IPAdapter.Subfolder)
	cfg.IPAdapter.WeightName = cmp.Or(cfg.IPAdapter.WeightName, def.IPAdapter.WeightName)
	cfg.IPAdapter.FaceWeightName = cmp.Or(cfg.IPAdapter.FaceWeightName, def.IPAdapter.FaceWeightName)
	cfg.IPAdapter.ImageEncoderFolder = cmp.Or(cfg.IPAdapter.ImageEncoderFolder, def.IPAdapter.ImageEncoderFolder)
	cfg.IPAdapter.DefaultStyleStrength = cmp.Or(cfg.IPAdapter.DefaultStyleStrength, def.IPAdapter.DefaultStyleStrength)
	cfg.IPAdapter.DefaultSubjectStrength = cmp.Or(cfg.IPAdapter.DefaultSubjectStrength, def.IPAdapter.DefaultSubjectStrength)
	cfg.IPAdapter.StyleLayoutRatio = cmp.Or(cfg.IPAdapter.StyleLayoutRatio, def.IPAdapter.StyleLayoutRatio)
	cfg.IPAdapter.MaxUploadMB = cmp.Or(cfg.IPAdapter.MaxUploadMB, def.IPAdapter.MaxUploadMB)
	cfg.HuggingFace.BaseURL = cmp.Or(cfg.HuggingFace.BaseURL, def.HuggingFace.BaseURL)
	cfg.Civitai.BaseURL = cmp.Or(cfg.Civitai.BaseURL, def.Civitai.BaseURL)
	cfg.Civitai.APITimeoutSec = cmp.Or(cfg.Civitai.APITimeoutSec, def.Civitai.APITimeoutSec)
	cfg.Civitai.DefaultPageLimit = cmp.Or(cfg.Civitai.DefaultPageLimit, def.Civitai.DefaultPageLimit)
}

func defaultCivitai() Civitai {
	return Civitai{
		BaseURL:          "https://civitai.com/api/v1",
		APITimeoutSec:    15,
		DefaultPageLimit: 10,
	}
}
