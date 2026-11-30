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
	HuggingFace HuggingFace `json:"huggingface"`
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
	StylesDir      string `json:"styles_dir"`
	WebDir         string `json:"web_dir"`
	OutputDir      string `json:"output_dir"`
	SafetensorsDir string `json:"safetensors_dir"`
	OpenVINODir    string `json:"openvino_dir"`
	WorkerScript   string `json:"worker_script"`
	OpenVINOWorker string `json:"openvino_worker"`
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
		HuggingFace: defaultHuggingFace(),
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
		StylesDir:      "styles",
		WebDir:         "web",
		OutputDir:      "output",
		SafetensorsDir: filepath.Join("models", "Stable-diffusion"),
		OpenVINODir:    filepath.Join("models", "OpenVINO"),
		WorkerScript:   filepath.Join("engine", "worker.py"),
		OpenVINOWorker: filepath.Join("engine", "openvino_worker.py"),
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
	cfg.Paths.WebDir = cmp.Or(cfg.Paths.WebDir, def.Paths.WebDir)
	cfg.Paths.OutputDir = cmp.Or(cfg.Paths.OutputDir, def.Paths.OutputDir)
	cfg.Paths.SafetensorsDir = cmp.Or(cfg.Paths.SafetensorsDir, def.Paths.SafetensorsDir)
	cfg.Paths.OpenVINODir = cmp.Or(cfg.Paths.OpenVINODir, def.Paths.OpenVINODir)
	cfg.HuggingFace.BaseURL = cmp.Or(cfg.HuggingFace.BaseURL, def.HuggingFace.BaseURL)
}
