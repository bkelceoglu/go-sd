package engine

import "time"

// EngineType identifies the active inference runtime.
const (
	EngineIPEX     = "ipex"
	EngineOpenVINO = "openvino"
)

// JobRequest represents a generation or control command sent to the worker.
type JobRequest struct {
	ID             string  `json:"id,omitempty"`
	Prompt         string  `json:"prompt,omitempty"`
	NegativePrompt string  `json:"negative_prompt,omitempty"`
	Width          int     `json:"width,omitzero"`
	Height         int     `json:"height,omitzero"`
	Steps          int     `json:"steps,omitzero"`
	CFGScale       float64 `json:"cfg_scale,omitzero"`
	Seed           int64   `json:"seed,omitzero"`
	OutputPath     string  `json:"output_path,omitempty"`
	Command        string  `json:"command,omitempty"`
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
	ID         string `json:"id"`
	Status     string `json:"status"`
	Step       int    `json:"step"`
	TotalSteps int    `json:"total_steps"`
	Percentage int    `json:"percentage"`
	Preview    string `json:"preview,omitempty"`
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
