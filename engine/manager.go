package engine

import (
	"bufio"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"
)

var (
	// ErrModelNotLoaded indicates generation was requested while in standby mode.
	ErrModelNotLoaded = errors.New("engine: model is not loaded in memory")
	// ErrWorkerNotRunning indicates health checks failed because no worker is active.
	ErrWorkerNotRunning = errors.New("engine: worker is not running")
	// ErrLoadTimeout indicates the worker did not emit a ready signal within LoadTimeout.
	ErrLoadTimeout = errors.New("engine: timeout waiting for worker ready signal")
)

type workerTarget struct {
	pythonBin  string
	scriptPath string
	device     string
	engineType string
}

// DefaultVenvRelativePath returns the OS-specific relative path to .venv's Python binary.
func DefaultVenvRelativePath() string {
	if runtime.GOOS == "windows" {
		return filepath.Join(".venv", "Scripts", "python.exe")
	}
	return filepath.Join(".venv", "bin", "python")
}

func resolveDefaultPythonPath() string {
	if abs, err := filepath.Abs(DefaultVenvRelativePath()); err == nil {
		if _, statErr := os.Stat(abs); statErr == nil {
			return abs
		}
	}
	if runtime.GOOS == "windows" {
		return "python"
	}
	return "python3"
}

func normalizeConfig(cfg Config) Config {
	cfg.ActiveEngine = cmp.Or(cfg.ActiveEngine, EngineIPEX)
	if cfg.PythonPath == "" {
		cfg.PythonPath = resolveDefaultPythonPath()
	}
	cfg.OpenVINOPythonPath = cmp.Or(cfg.OpenVINOPythonPath, cfg.PythonPath)
	cfg.WorkerScript = cmp.Or(cfg.WorkerScript, filepath.Join("engine", "worker.py"))
	cfg.OpenVINOWorker = cmp.Or(cfg.OpenVINOWorker, filepath.Join("engine", "openvino_worker.py"))
	cfg.SafetensorsDir = cmp.Or(cfg.SafetensorsDir, filepath.Join("models", "Stable-diffusion"))
	cfg.OpenVINODir = cmp.Or(cfg.OpenVINODir, filepath.Join("models", "OpenVINO"))
	cfg.Device = cmp.Or(cfg.Device, "xpu")
	cfg.OpenVINODevice = cmp.Or(cfg.OpenVINODevice, "GPU")
	cfg.LoadTimeout = cmp.Or(cfg.LoadTimeout, 120*time.Second)
	cfg.UnloadTimeout = cmp.Or(cfg.UnloadTimeout, 1500*time.Millisecond)
	cfg.KillTimeout = cmp.Or(cfg.KillTimeout, 2*time.Second)
	return cfg
}

// Manager supervises the headless diffusion worker subprocess lifecycle.
type Manager struct {
	config    Config
	cmd       *exec.Cmd
	stdin     io.WriteCloser
	stdout    *bufio.Reader
	mu        sync.Mutex
	isReady   bool
	device    string
	modelName string
}

// New creates an initialized Manager with normalized fallback configuration.
func New(cfg Config) *Manager {
	return &Manager{config: normalizeConfig(cfg)}
}

// Start launches the configured default model and waits for readiness.
func (m *Manager) Start(ctx context.Context) error {
	return m.LoadModel(ctx, m.config.ModelPath, nil)
}

// LoadModel loads modelPath using the currently selected engine.
func (m *Manager) LoadModel(ctx context.Context, modelPath string, onProgress func(ModelProgress)) error {
	return m.LoadModelWithEngine(ctx, modelPath, m.ActiveEngine(), onProgress)
}

// LoadModelWithEngine starts or hot-swaps the worker subprocess for modelPath and engineType.
func (m *Manager) LoadModelWithEngine(
	ctx context.Context,
	modelPath string,
	engineType string,
	onProgress func(ModelProgress),
) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	m.updateTargetConfig(modelPath, engineType)
	m.releaseExistingWorker(onProgress)

	target := m.resolveWorkerTarget()
	emitModelProgress(onProgress, ModelProgress{
		Status:     "loading",
		Percentage: 20,
		Message:    fmt.Sprintf("Spawning %s worker on %s...", strings.ToUpper(target.engineType), target.device),
		Model:      filepath.Base(m.config.ModelPath),
		Engine:     target.engineType,
	})

	if err := m.spawnWorkerProcess(target); err != nil {
		return err
	}
	return m.awaitReadySignal(ctx, onProgress)
}

func (m *Manager) updateTargetConfig(modelPath, engineType string) {
	m.config.ActiveEngine = cmp.Or(engineType, m.config.ActiveEngine, EngineIPEX)
	if modelPath != "" {
		m.config.ModelPath = modelPath
	}
}

func (m *Manager) releaseExistingWorker(onProgress func(ModelProgress)) {
	if m.cmd == nil || m.cmd.Process == nil {
		return
	}
	emitModelProgress(onProgress, ModelProgress{
		Status:     "unloading",
		Percentage: 10,
		Message:    "Releasing previous model from memory...",
		Engine:     m.config.ActiveEngine,
	})
	m.terminateSubprocess(m.config.KillTimeout)
}

func (m *Manager) resolveWorkerTarget() workerTarget {
	if m.config.ActiveEngine == EngineOpenVINO {
		return workerTarget{
			pythonBin:  cmp.Or(m.config.OpenVINOPythonPath, m.config.PythonPath),
			scriptPath: m.config.OpenVINOWorker,
			device:     m.config.OpenVINODevice,
			engineType: EngineOpenVINO,
		}
	}
	return workerTarget{
		pythonBin:  m.config.PythonPath,
		scriptPath: m.config.WorkerScript,
		device:     m.config.Device,
		engineType: EngineIPEX,
	}
}

func (m *Manager) spawnWorkerProcess(target workerTarget) error {
	args := []string{target.scriptPath, "--model", m.config.ModelPath}
	if target.device != "" {
		args = append(args, "--device", target.device)
	}

	cmd := exec.Command(target.pythonBin, args...)
	cmd.Stderr = os.Stderr

	stdin, stdoutPipe, err := openWorkerPipes(cmd)
	if err != nil {
		return err
	}
	if err := cmd.Start(); err != nil {
		_ = stdin.Close()
		_ = stdoutPipe.Close()
		return fmt.Errorf("launching %s worker: %w", target.engineType, err)
	}

	m.cmd = cmd
	m.stdin = stdin
	m.stdout = bufio.NewReader(stdoutPipe)
	return nil
}

func openWorkerPipes(cmd *exec.Cmd) (io.WriteCloser, io.ReadCloser, error) {
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, nil, fmt.Errorf("creating worker stdin pipe: %w", err)
	}
	stdoutPipe, err := cmd.StdoutPipe()
	if err != nil {
		_ = stdin.Close()
		return nil, nil, fmt.Errorf("creating worker stdout pipe: %w", err)
	}
	return stdin, stdoutPipe, nil
}

func (m *Manager) awaitReadySignal(ctx context.Context, onProgress func(ModelProgress)) error {
	readyCh := make(chan error, 1)
	go func() {
		readyCh <- m.readStartupStream(onProgress)
	}()

	select {
	case err := <-readyCh:
		return err
	case <-time.After(m.config.LoadTimeout):
		m.terminateSubprocess(m.config.KillTimeout)
		return ErrLoadTimeout
	case <-ctx.Done():
		m.terminateSubprocess(m.config.KillTimeout)
		return ctx.Err()
	}
}

func (m *Manager) readStartupStream(onProgress func(ModelProgress)) error {
	for {
		line, err := m.stdout.ReadString('\n')
		if err != nil {
			return fmt.Errorf("reading worker startup output: %w", err)
		}
		done, streamErr := m.handleStartupLine(strings.TrimSpace(line), onProgress)
		if done || streamErr != nil {
			return streamErr
		}
	}
}

func (m *Manager) handleStartupLine(line string, onProgress func(ModelProgress)) (bool, error) {
	if line == "" {
		return false, nil
	}
	var prog ModelProgress
	if err := json.Unmarshal([]byte(line), &prog); err != nil {
		return false, nil
	}
	switch prog.Status {
	case "loading":
		emitModelProgress(onProgress, prog)
		return false, nil
	case "ready":
		m.markReady(prog)
		emitModelProgress(onProgress, prog)
		return true, nil
	case "error", "fatal_error":
		msg := cmp.Or(prog.Error, prog.Message, "unknown startup failure")
		return true, fmt.Errorf("worker startup failed: %s", msg)
	default:
		return false, nil
	}
}

func (m *Manager) markReady(prog ModelProgress) {
	m.isReady = true
	m.device = prog.Device
	m.modelName = prog.Model
}

// UnloadModel stops any running worker and reclaims accelerator memory.
func (m *Manager) UnloadModel() error {
	return m.UnloadModelWithProgress(context.Background(), nil)
}

// UnloadModelWithProgress stops any active worker while emitting milestone updates.
func (m *Manager) UnloadModelWithProgress(ctx context.Context, onProgress func(ModelProgress)) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.cmd == nil || m.cmd.Process == nil {
		emitModelProgress(onProgress, ModelProgress{
			Status:     "unloaded",
			Percentage: 100,
			Message:    "Engine is already in standby (0 MB reserved)",
		})
		return nil
	}

	emitModelProgress(onProgress, ModelProgress{
		Status:     "unloading",
		Percentage: 30,
		Message:    "Signaling worker to flush device memory...",
	})
	m.terminateSubprocess(m.config.UnloadTimeout)
	emitModelProgress(onProgress, ModelProgress{
		Status:     "unloaded",
		Percentage: 100,
		Message:    "Model unloaded and accelerator memory released",
	})
	return ctx.Err()
}

// Generate runs a single job without streaming intermediate step callbacks.
func (m *Manager) Generate(ctx context.Context, req JobRequest) (*JobResult, error) {
	return m.GenerateWithProgress(ctx, req, nil)
}

// GenerateWithProgress dispatches req to the active worker and streams step updates.
func (m *Manager) GenerateWithProgress(
	ctx context.Context,
	req JobRequest,
	onProgress func(JobProgress),
) (*JobResult, error) {
	m.mu.Lock()
	defer m.mu.Unlock()

	if !m.isWorkerActive() {
		return nil, ErrModelNotLoaded
	}
	if err := m.sendCommand(req); err != nil {
		return nil, err
	}

	stopCancelWatch := context.AfterFunc(ctx, func() {
		if m.cmd != nil && m.cmd.Process != nil {
			_ = m.cmd.Process.Kill()
		}
	})
	defer stopCancelWatch()

	return m.readGenerationStream(ctx, onProgress)
}

func (m *Manager) sendCommand(req JobRequest) error {
	payload, err := json.Marshal(req)
	if err != nil {
		return fmt.Errorf("marshaling worker request: %w", err)
	}
	if _, err := m.stdin.Write(append(payload, '\n')); err != nil {
		m.isReady = false
		return fmt.Errorf("writing to worker stdin: %w", err)
	}
	return nil
}

func (m *Manager) readGenerationStream(ctx context.Context, onProgress func(JobProgress)) (*JobResult, error) {
	for {
		line, err := m.stdout.ReadString('\n')
		if err != nil {
			m.isReady = false
			return nil, wrapStreamReadError(ctx, err)
		}
		res, done, genErr := m.parseGenerationLine(strings.TrimSpace(line), onProgress)
		if done || genErr != nil {
			return res, genErr
		}
	}
}

func wrapStreamReadError(ctx context.Context, err error) error {
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if errors.Is(err, io.EOF) {
		return errors.New("engine: worker process terminated unexpectedly")
	}
	return fmt.Errorf("reading worker output: %w", err)
}

func (m *Manager) parseGenerationLine(line string, onProgress func(JobProgress)) (*JobResult, bool, error) {
	if line == "" {
		return nil, false, nil
	}
	var raw struct {
		Status string `json:"status"`
	}
	if err := json.Unmarshal([]byte(line), &raw); err != nil {
		return nil, false, nil
	}
	switch raw.Status {
	case "progress":
		emitJobProgress(line, onProgress)
		return nil, false, nil
	case "success", "error":
		res, err := decodeJobResult(line, m.config.ActiveEngine)
		return res, true, err
	default:
		return nil, false, nil
	}
}

func emitJobProgress(line string, onProgress func(JobProgress)) {
	if onProgress == nil {
		return
	}
	var prog JobProgress
	if err := json.Unmarshal([]byte(line), &prog); err == nil {
		onProgress(prog)
	}
}

func decodeJobResult(line, activeEngine string) (*JobResult, error) {
	var res JobResult
	if err := json.Unmarshal([]byte(line), &res); err != nil {
		return nil, fmt.Errorf("decoding worker result: %w", err)
	}
	if res.Status == "error" {
		return &res, fmt.Errorf("worker generation failed: %s", res.Error)
	}
	res.Engine = activeEngine
	return &res, nil
}

// Ping verifies that the active worker process responds to a health check.
func (m *Manager) Ping(ctx context.Context) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	if !m.isWorkerActive() {
		return ErrWorkerNotRunning
	}
	if err := m.sendCommand(JobRequest{Command: "ping"}); err != nil {
		return err
	}
	line, err := m.stdout.ReadString('\n')
	if err != nil {
		return fmt.Errorf("reading ping response: %w", err)
	}
	var res JobResult
	if err := json.Unmarshal([]byte(strings.TrimSpace(line)), &res); err != nil || res.Status != "pong" {
		return errors.New("engine: invalid ping response")
	}
	return ctx.Err()
}

// Close terminates any active worker subprocess cleanly.
func (m *Manager) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.terminateSubprocess(m.config.KillTimeout)
	return nil
}

func (m *Manager) terminateSubprocess(gracePeriod time.Duration) {
	m.isReady = false
	if m.stdin != nil {
		b, _ := json.Marshal(JobRequest{Command: "unload"})
		_, _ = m.stdin.Write(append(b, '\n'))
		_ = m.stdin.Close()
	}
	if m.cmd != nil && m.cmd.Process != nil {
		waitOrKillProcess(m.cmd, gracePeriod)
	}
	m.cmd = nil
	m.stdin = nil
	m.stdout = nil
}

func waitOrKillProcess(cmd *exec.Cmd, gracePeriod time.Duration) {
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()

	select {
	case <-done:
	case <-time.After(gracePeriod):
		_ = cmd.Process.Kill()
		<-done
	}
}

// Info returns the active device label, loaded model name, and readiness state.
func (m *Manager) Info() (device string, model string, isReady bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.device, m.modelName, m.isWorkerActive()
}

// ActiveEngine returns the currently selected engine identifier.
func (m *Manager) ActiveEngine() string {
	m.mu.Lock()
	defer m.mu.Unlock()
	return cmp.Or(m.config.ActiveEngine, EngineIPEX)
}

// ConfigSnapshot returns a value copy of the current engine configuration.
func (m *Manager) ConfigSnapshot() Config {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.config
}

func (m *Manager) isWorkerActive() bool {
	return m.isReady && m.cmd != nil && m.cmd.Process != nil
}

func emitModelProgress(fn func(ModelProgress), prog ModelProgress) {
	if fn != nil {
		fn(prog)
	}
}
