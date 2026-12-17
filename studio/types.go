package studio

import (
	"context"
	"time"

	"github.com/bkelceoglu/go-sd/config"
	"github.com/bkelceoglu/go-sd/engine"
)

// EngineSupervisor defines the consumer interface required by the Studio HTTP layer.
type EngineSupervisor interface {
	LoadModelWithEngine(ctx context.Context, modelPath, engineType string, onProgress func(engine.ModelProgress)) error
	UnloadModel() error
	UnloadModelWithProgress(ctx context.Context, onProgress func(engine.ModelProgress)) error
	GenerateWithProgress(ctx context.Context, req engine.JobRequest, onProgress func(engine.JobProgress)) (*engine.JobResult, error)
	Info() (device string, model string, isReady bool)
	ActiveEngine() string
	ConfigSnapshot() engine.Config
	ScanAvailableModels(extraSafetensorsDir string, engineFilter string) []engine.ModelInfo
}

var _ EngineSupervisor = (*engine.Manager)(nil)

// ServerDeps bundles dependencies and resolved settings for NewServer.
type ServerDeps struct {
	Manager       EngineSupervisor
	Exporter      *Exporter
	Downloader    *HFDownloader
	Civitai       *CivitaiClient
	Styles        *StyleStore
	Negatives     *NegativeStore
	Loras         *LoraStore
	ServerCfg     config.Server
	PathsCfg      config.Paths
	IPAdapterCfg  config.IPAdapter
	ControlNetCfg config.ControlNet
}

// StyleImageInput represents one uploaded style reference image with its relative blend weight.
type StyleImageInput struct {
	Data   string  `json:"data"`
	Weight float64 `json:"weight,omitzero"`
}

// SubjectImageInput represents one uploaded subject, pet, or object reference image.
type SubjectImageInput struct {
	Data     string  `json:"data"`
	Strength float64 `json:"strength,omitzero"`
	Role     string  `json:"role,omitempty"`
	Region   string  `json:"region,omitempty"`
}

// GenerationRequest encapsulates image generation parameters submitted from the UI.
type GenerationRequest struct {
	Prompt           string              `json:"prompt"`
	NegativePrompt   string              `json:"negative_prompt"`
	PresetID         string              `json:"preset_id"`
	Width            int                 `json:"width"`
	Height           int                 `json:"height"`
	DPI              int                 `json:"dpi,omitzero"`
	Steps            int                 `json:"steps"`
	CFGScale         float64             `json:"cfg_scale"`
	Seed             int64               `json:"seed"`
	BatchCount       int                 `json:"batch_count"`
	Scheduler        string              `json:"scheduler,omitempty"`
	HiresEnabled     bool                `json:"hires_enabled,omitempty"`
	HiresScale       float64             `json:"hires_scale,omitzero"`
	HiresDenoise     float64             `json:"hires_denoise,omitzero"`
	HiresSteps       int                 `json:"hires_steps,omitzero"`
	LoraID           string              `json:"lora_id,omitempty"`
	LoraWeight       float64             `json:"lora_weight,omitzero"`
	DetailerEnabled  bool                `json:"detailer_enabled,omitempty"`
	DetailerMode     string              `json:"detailer_mode,omitempty"`
	DetailerDenoise  float64             `json:"detailer_denoise,omitzero"`
	StyleImageData   string              `json:"style_image_data,omitempty"`
	StyleImages      []StyleImageInput   `json:"style_images,omitempty"`
	StyleStrength    float64             `json:"style_strength,omitzero"`
	StyleBlendMode   string              `json:"style_blend_mode,omitempty"`
	SubjectImageData string              `json:"subject_image_data,omitempty"`
	SubjectImages    []SubjectImageInput `json:"subject_images,omitempty"`
	SubjectStrength  float64             `json:"subject_strength,omitzero"`
}

// GeneratedImage represents metadata of an artwork rendered or stored on disk.
type GeneratedImage struct {
	ID             string    `json:"id"`
	Filename       string    `json:"filename"`
	DateFolder     string    `json:"date_folder,omitempty"`
	URL            string    `json:"url"`
	Prompt         string    `json:"prompt"`
	NegativePrompt string    `json:"negative_prompt,omitempty"`
	Seed           int64     `json:"seed,omitzero"`
	Width          int       `json:"width"`
	Height         int       `json:"height"`
	Steps          int       `json:"steps,omitzero"`
	CFGScale       float64   `json:"cfg_scale,omitzero"`
	ElapsedSeconds float64   `json:"elapsed_seconds,omitzero"`
	CreatedAt      time.Time `json:"created_at"`
}

// ExportRequest defines storefront bundle packaging parameters.
type ExportRequest struct {
	Platform      string   `json:"platform"`
	Title         string   `json:"title"`
	SelectedFiles []string `json:"selected_files"`
	Price         float64  `json:"price"`
	CustomTags    string   `json:"custom_tags"`
}

// ExportResult contains generated bundle artifacts and download URLs.
type ExportResult struct {
	Platform    string    `json:"platform"`
	BundleName  string    `json:"bundle_name"`
	ZipFilename string    `json:"zip_filename"`
	ZipURL      string    `json:"zip_url"`
	CoverURL    string    `json:"cover_url,omitempty"`
	CSVURL      string    `json:"csv_url,omitempty"`
	ItemCount   int       `json:"item_count"`
	Tags        []string  `json:"tags"`
	Title       string    `json:"title"`
	Description string    `json:"description"`
	CreatedAt   time.Time `json:"created_at"`
}

// SystemStatus provides live telemetry on the inference engine and accelerator.
type SystemStatus struct {
	Ready           bool               `json:"ready"`
	Device          string             `json:"device"`
	Model           string             `json:"model"`
	StatusMsg       string             `json:"status_msg"`
	ActiveEngine    string             `json:"active_engine"`
	AvailableModels []engine.ModelInfo `json:"available_models"`
}

// ModelLoadRequest specifies which checkpoint and engine to activate.
type ModelLoadRequest struct {
	ModelPath string `json:"model_path"`
	Engine    string `json:"engine,omitempty"`
}

// DeleteGalleryRequest lists image filenames selected for deletion.
type DeleteGalleryRequest struct {
	Filenames []string `json:"filenames"`
}

// EditImageRequest holds parameters for editing an existing output image without overwriting it.
type EditImageRequest struct {
	SourceFilename         string  `json:"source_filename"`
	PresetID               string  `json:"preset_id,omitempty"`
	Prompt                 string  `json:"prompt"`
	NegativePrompt         string  `json:"negative_prompt,omitempty"`
	Mode                   string  `json:"mode,omitempty"`         // "inpaint" | "erase_object" | "img2img" | "controlnet"
	InpaintArea            string  `json:"inpaint_area,omitempty"` // "only_masked" | "whole_picture"
	Denoise                float64 `json:"denoise,omitempty"`
	Padding                int     `json:"padding,omitempty"`
	MaskBlur               int     `json:"mask_blur,omitempty"`
	Steps                  int     `json:"steps,omitempty"`
	CFGScale               float64 `json:"cfg_scale,omitempty"`
	Seed                   int64   `json:"seed,omitempty"`
	Scheduler              string  `json:"scheduler,omitempty"`
	MaskDataURL            string  `json:"mask_data_url,omitempty"`
	LoraID                 string  `json:"lora_id,omitempty"`
	LoraWeight             float64 `json:"lora_weight,omitempty"`
	ControlNetModelID      string  `json:"controlnet_model_id,omitempty"`
	ControlNetScale        float64 `json:"controlnet_scale,omitempty"`
	ControlNetEnd          float64 `json:"controlnet_end,omitempty"`
	ControlNetPreprocessor string  `json:"controlnet_preprocessor,omitempty"`
}

// ReferenceConfigResponse exposes externalized reference limits and cost parameters to the UI.
type ReferenceConfigResponse struct {
	MaxStyleImages         int                   `json:"max_style_images"`
	MaxSubjectImages       int                   `json:"max_subject_images"`
	DefaultStyleBlendMode  string                `json:"default_style_blend_mode"`
	DefaultStyleStrength   float64               `json:"default_style_strength"`
	DefaultSubjectStrength float64               `json:"default_subject_strength"`
	CanvasPresets          []config.CanvasPreset `json:"canvas_presets"`
	DefaultDPI             int                   `json:"default_dpi"`
	DPIOptions             []int                 `json:"dpi_options"`
	Cost                   config.ReferenceCost  `json:"cost"`
}
