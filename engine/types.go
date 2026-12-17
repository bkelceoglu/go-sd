package engine

import "time"

// EngineType identifies the active inference runtime.
const (
	EngineIPEX     = "ipex"
	EngineOpenVINO = "openvino"
	EngineLora     = "lora"
)

// StyleRefSpec describes one staged style reference file path and its relative blend weight.
type StyleRefSpec struct {
	Path   string  `json:"path"`
	Weight float64 `json:"weight"`
}

// SubjectRefSpec describes one staged subject/pet/object reference file path and conditioning parameters.
type SubjectRefSpec struct {
	Path     string  `json:"path"`
	Strength float64 `json:"strength"`
	Role     string  `json:"role,omitempty"`
	Region   string  `json:"region,omitempty"`
}

// JobRequest represents a generation or control command sent to the worker.
type JobRequest struct {
	ID                     string           `json:"id,omitempty"`
	Prompt                 string           `json:"prompt,omitempty"`
	NegativePrompt         string           `json:"negative_prompt,omitempty"`
	Width                  int              `json:"width,omitzero"`
	Height                 int              `json:"height,omitzero"`
	DPI                    int              `json:"dpi,omitzero"`
	Steps                  int              `json:"steps,omitzero"`
	CFGScale               float64          `json:"cfg_scale,omitzero"`
	Seed                   int64            `json:"seed,omitzero"`
	Scheduler              string           `json:"scheduler,omitempty"`
	HiresEnabled           bool             `json:"hires_enabled,omitempty"`
	HiresScale             float64          `json:"hires_scale,omitzero"`
	HiresDenoise           float64          `json:"hires_denoise,omitzero"`
	HiresSteps             int              `json:"hires_steps,omitzero"`
	LoraPath               string           `json:"lora_path,omitempty"`
	LoraWeight             float64          `json:"lora_weight,omitzero"`
	DetailerEnabled        bool             `json:"detailer_enabled,omitempty"`
	DetailerMode           string           `json:"detailer_mode,omitempty"`
	DetailerDenoise        float64          `json:"detailer_denoise,omitzero"`
	OutputPath             string           `json:"output_path,omitempty"`
	StyleImagePath         string           `json:"style_image_path,omitempty"`
	StyleImages            []StyleRefSpec   `json:"style_images,omitempty"`
	StyleStrength          float64          `json:"style_strength,omitzero"`
	StyleBlendMode         string           `json:"style_blend_mode,omitempty"`
	SubjectImagePath       string           `json:"subject_image_path,omitempty"`
	SubjectImages          []SubjectRefSpec `json:"subject_images,omitempty"`
	SubjectStrength        float64          `json:"subject_strength,omitzero"`
	StyleLayoutRatio       float64          `json:"style_layout_ratio,omitzero"`
	FGModelRepo            string           `json:"fg_model_repo,omitempty"`
	FGModelFile            string           `json:"fg_model_file,omitempty"`
	IPRepoID               string           `json:"ip_repo_id,omitempty"`
	IPSubfolder            string           `json:"ip_subfolder,omitempty"`
	IPWeightName           string           `json:"ip_weight_name,omitempty"`
	IPFaceWeightName       string           `json:"ip_face_weight_name,omitempty"`
	IPEncoderFolder        string           `json:"ip_encoder_folder,omitempty"`
	IPCacheDir             string           `json:"ip_cache_dir,omitempty"`
	EditSourcePath         string           `json:"edit_source_path,omitempty"`
	EditMaskPath           string           `json:"edit_mask_path,omitempty"`
	EditMode               string           `json:"edit_mode,omitempty"`
	EditInpaintArea        string           `json:"edit_inpaint_area,omitempty"`
	EditDenoise            float64          `json:"edit_denoise,omitzero"`
	EditPadding            int              `json:"edit_padding,omitzero"`
	EditMaskBlur           int              `json:"edit_mask_blur,omitzero"`
	EditFillMasked         bool             `json:"edit_fill_masked,omitempty"`
	ControlNetRepoID       string           `json:"controlnet_repo_id,omitempty"`
	ControlNetCacheDir     string           `json:"controlnet_cache_dir,omitempty"`
	ControlNetScale        float64          `json:"controlnet_scale,omitzero"`
	ControlNetEnd          float64          `json:"controlnet_end,omitzero"`
	ControlNetPreprocessor string           `json:"controlnet_preprocessor,omitempty"`
	Command                string           `json:"command,omitempty"`
}

// JobResult represents the completion or error payload returned by the worker.
type JobResult struct {
	ID             string  `json:"id"`
	Status         string  `json:"status"`
	OutputPath     string  `json:"output_path,omitempty"`
	ElapsedSeconds float64 `json:"elapsed_seconds,omitzero"`
	Seed           int64   `json:"seed,omitzero"`
	Width          int     `json:"width,omitzero"`
	Height         int     `json:"height,omitzero"`
	Error          string  `json:"error,omitempty"`
	Device         string  `json:"device,omitempty"`
	Model          string  `json:"model,omitempty"`
	Engine         string  `json:"engine,omitempty"`
}

// JobProgress represents streaming step updates emitted during generation.
type JobProgress struct {
	ID           string `json:"id"`
	Status       string `json:"status"`
	Step         int    `json:"step"`
	TotalSteps   int    `json:"total_steps"`
	Percentage   int    `json:"percentage"`
	Preview      string `json:"preview,omitempty"`
	StageMessage string `json:"stage_message,omitempty"`
}

// Config specifies all externalized paths, devices, and timeouts for Manager.
type Config struct {
	PythonPath         string        `json:"python_path"`
	OpenVINOPythonPath string        `json:"openvino_python_path"`
	WorkerScript       string        `json:"worker_script"`
	OpenVINOWorker     string        `json:"openvino_worker"`
	SafetensorsDir     string        `json:"safetensors_dir"`
	OpenVINODir        string        `json:"openvino_dir"`
	ModelPath          string        `json:"model_path"`
	Device             string        `json:"device"`
	OpenVINODevice     string        `json:"openvino_device"`
	ActiveEngine       string        `json:"active_engine"`
	LoadTimeout        time.Duration `json:"load_timeout,omitzero"`
	UnloadTimeout      time.Duration `json:"unload_timeout,omitzero"`
	KillTimeout        time.Duration `json:"kill_timeout,omitzero"`
}

// ModelProgress represents streaming milestones when loading or unloading a model.
type ModelProgress struct {
	Status     string `json:"status"`
	Percentage int    `json:"percentage"`
	Message    string `json:"message"`
	Model      string `json:"model,omitempty"`
	Device     string `json:"device,omitempty"`
	Engine     string `json:"engine,omitempty"`
	Error      string `json:"error,omitempty"`
}

// ModelInfo describes a discovered safetensors or OpenVINO model on disk.
type ModelInfo struct {
	Name     string  `json:"name"`
	Filename string  `json:"filename"`
	Path     string  `json:"path"`
	SizeGB   float64 `json:"size_gb"`
	IsActive bool    `json:"is_active"`
	Engine   string  `json:"engine"`
}
