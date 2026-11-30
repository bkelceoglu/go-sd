package engine

import (
	"errors"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"strings"
)

type scanState struct {
	activePath   string
	activeEngine string
	isReady      bool
	ovDirClean   string
	seenPaths    map[string]bool
}

// ScanAvailableModels discovers checkpoints matching engineFilter ("ipex", "openvino", or "" for all).
func (m *Manager) ScanAvailableModels(extraSafetensorsDir string, engineFilter string) []ModelInfo {
	state := m.currentScanState()
	models := []ModelInfo{}

	if shouldScanEngine(engineFilter, EngineIPEX) {
		dirs := uniqueNonEmptyDirs(extraSafetensorsDir, m.config.SafetensorsDir)
		models = append(models, scanSafetensorsDirs(dirs, state)...)
	}
	if shouldScanEngine(engineFilter, EngineOpenVINO) {
		models = append(models, scanOpenVINODir(m.config.OpenVINODir, state)...)
	}
	return models
}

func (m *Manager) currentScanState() scanState {
	m.mu.Lock()
	defer m.mu.Unlock()
	ovAbs, err := filepath.Abs(m.config.OpenVINODir)
	if err != nil {
		ovAbs = filepath.Clean(m.config.OpenVINODir)
	}
	return scanState{
		activePath:   m.config.ModelPath,
		activeEngine: m.config.ActiveEngine,
		isReady:      m.isWorkerActive(),
		ovDirClean:   ovAbs,
		seenPaths:    map[string]bool{},
	}
}

func shouldScanEngine(filter, target string) bool {
	return filter == "" || filter == "all" || filter == target
}

func uniqueNonEmptyDirs(dirs ...string) []string {
	out := make([]string, 0, len(dirs))
	seen := map[string]bool{}
	for _, dir := range dirs {
		if dir == "" {
			continue
		}
		clean := filepath.Clean(dir)
		if !seen[clean] {
			seen[clean] = true
			out = append(out, clean)
		}
	}
	return out
}

func scanSafetensorsDirs(dirs []string, state scanState) []ModelInfo {
	found := []ModelInfo{}
	for _, dir := range dirs {
		if _, err := os.Stat(dir); errors.Is(err, os.ErrNotExist) {
			continue
		}
		_ = filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
			if err != nil || d == nil || d.IsDir() {
				return nil
			}
			if item, ok := inspectSafetensorsEntry(path, d, state); ok {
				found = append(found, item)
			}
			return nil
		})
	}
	return found
}

func inspectSafetensorsEntry(path string, d fs.DirEntry, state scanState) (ModelInfo, bool) {
	if !strings.HasSuffix(strings.ToLower(d.Name()), ".safetensors") {
		return ModelInfo{}, false
	}
	absPath, err := filepath.Abs(path)
	if err != nil {
		absPath = path
	}
	if strings.HasPrefix(absPath, state.ovDirClean+string(os.PathSeparator)) || state.seenPaths[absPath] {
		return ModelInfo{}, false
	}
	state.seenPaths[absPath] = true

	fileSize := resolveFileSize(path, d)
	return ModelInfo{
		Name:     strings.TrimSuffix(d.Name(), filepath.Ext(d.Name())),
		Filename: d.Name(),
		Path:     absPath,
		SizeGB:   bytesToRoundedGB(fileSize),
		IsActive: absPath == state.activePath && state.isReady && state.activeEngine == EngineIPEX,
		Engine:   EngineIPEX,
	}, true
}

func resolveFileSize(path string, d fs.DirEntry) int64 {
	if fi, err := os.Stat(path); err == nil {
		return fi.Size()
	}
	if fi, err := d.Info(); err == nil {
		return fi.Size()
	}
	return 0
}

func scanOpenVINODir(ovDir string, state scanState) []ModelInfo {
	entries, err := os.ReadDir(ovDir)
	if err != nil {
		return []ModelInfo{}
	}
	found := make([]ModelInfo, 0, len(entries))
	for _, entry := range entries {
		fullPath := filepath.Join(ovDir, entry.Name())
		if item, ok := inspectOpenVINOEntry(fullPath, entry, state); ok {
			found = append(found, item)
		}
	}
	return found
}

func inspectOpenVINOEntry(fullPath string, entry os.DirEntry, state scanState) (ModelInfo, bool) {
	absPath, err := filepath.Abs(fullPath)
	if err != nil {
		absPath = fullPath
	}
	if state.seenPaths[absPath] {
		return ModelInfo{}, false
	}
	if entry.IsDir() {
		return inspectOpenVINOPackageDir(fullPath, absPath, entry.Name(), state)
	}
	if !strings.HasSuffix(strings.ToLower(entry.Name()), ".xml") {
		return ModelInfo{}, false
	}
	state.seenPaths[absPath] = true
	return ModelInfo{
		Name:     strings.TrimSuffix(entry.Name(), filepath.Ext(entry.Name())),
		Filename: entry.Name(),
		Path:     absPath,
		SizeGB:   bytesToRoundedGB(resolveFileSize(fullPath, entry)),
		IsActive: absPath == state.activePath && state.isReady && state.activeEngine == EngineOpenVINO,
		Engine:   EngineOpenVINO,
	}, true
}

func inspectOpenVINOPackageDir(fullPath, absPath, name string, state scanState) (ModelInfo, bool) {
	hasIR, totalBytes := summarizeOpenVINODir(fullPath)
	if !hasIR {
		return ModelInfo{}, false
	}
	state.seenPaths[absPath] = true
	return ModelInfo{
		Name:     name,
		Filename: name,
		Path:     absPath,
		SizeGB:   bytesToRoundedGB(totalBytes),
		IsActive: absPath == state.activePath && state.isReady && state.activeEngine == EngineOpenVINO,
		Engine:   EngineOpenVINO,
	}, true
}

func summarizeOpenVINODir(dirPath string) (hasIR bool, totalBytes int64) {
	_ = filepath.WalkDir(dirPath, func(_ string, d fs.DirEntry, err error) error {
		if err != nil || d == nil || d.IsDir() {
			return nil
		}
		if fi, infoErr := d.Info(); infoErr == nil {
			totalBytes += fi.Size()
		}
		lower := strings.ToLower(d.Name())
		if strings.HasSuffix(lower, ".xml") || d.Name() == "model_index.json" {
			hasIR = true
		}
		return nil
	})
	return hasIR, totalBytes
}

func bytesToRoundedGB(sizeBytes int64) float64 {
	const bytesPerGB = 1024 * 1024 * 1024
	return math.Round((float64(sizeBytes)/bytesPerGB)*10) / 10
}
