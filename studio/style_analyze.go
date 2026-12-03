package studio

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/exec"
	"strings"
	"time"

	"github.com/bkelceoglu/go-sd/engine"
)

// StyleAnalyzeRequest carries a base64-encoded reference image for visual style extraction.
type StyleAnalyzeRequest struct {
	ImageData string `json:"image_data"`
}

// DetectedStyleTrait describes one CLIP-scored visual style attribute.
type DetectedStyleTrait struct {
	Category string  `json:"category"`
	Label    string  `json:"label"`
	Score    float64 `json:"score"`
}

// StyleAnalyzeResult holds the proposed style recipe returned by engine/style_analyzer.py.
type StyleAnalyzeResult struct {
	ID             string               `json:"id"`
	Name           string               `json:"name"`
	PositiveSuffix string               `json:"positive_suffix"`
	NegativePrompt string               `json:"negative_prompt"`
	DetectedTraits []DetectedStyleTrait `json:"detected_traits,omitempty"`
}

func (s *Server) handleStyleAnalyze(w http.ResponseWriter, r *http.Request) {
	var req StyleAnalyzeRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil || strings.TrimSpace(req.ImageData) == "" {
		writeError(w, http.StatusBadRequest, "image_data is required")
		return
	}

	maxBytes := int64(cmp.Or(s.ipAdapterCfg.MaxUploadMB, 15)) * 1024 * 1024
	tmpPath, err := decodeAndStageTempImage(req.ImageData, "gosd_style_analyze_*.img", maxBytes)
	if err != nil {
		writeError(w, http.StatusBadRequest, fmt.Sprintf("invalid reference image: %v", err))
		return
	}
	defer func() { _ = os.Remove(tmpPath) }()

	result, err := s.runStyleAnalyzer(r.Context(), tmpPath)
	if err != nil {
		log.Printf("[STUDIO ERROR] Style analysis failed: %v", err)
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, result)
}

func (s *Server) runStyleAnalyzer(parentCtx context.Context, imagePath string) (*StyleAnalyzeResult, error) {
	ctx, cancel := context.WithTimeout(parentCtx, 180*time.Second)
	defer cancel()

	pythonPath := cmp.Or(s.manager.ConfigSnapshot().PythonPath, engine.DefaultVenvRelativePath())
	args := []string{
		s.pathsCfg.StyleAnalyzerScript,
		"--image", imagePath,
		"--taxonomy", s.pathsCfg.StyleTaxonomyPath,
	}
	if s.pathsCfg.StyleCacheDir != "" {
		args = append(args, "--cache-dir", s.pathsCfg.StyleCacheDir)
	}

	var stdout, stderr bytes.Buffer
	cmd := exec.CommandContext(ctx, pythonPath, args...)
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		detail := strings.TrimSpace(stderr.String())
		if detail == "" {
			detail = err.Error()
		}
		return nil, fmt.Errorf("style analyzer failed: %s", detail)
	}

	var res StyleAnalyzeResult
	if err := json.Unmarshal(stdout.Bytes(), &res); err != nil {
		return nil, fmt.Errorf("parsing style analyzer output: %w", err)
	}
	return &res, nil
}

func (s *Server) handleStyleSave(w http.ResponseWriter, r *http.Request) {
	var preset StylePreset
	if err := json.NewDecoder(r.Body).Decode(&preset); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON payload")
		return
	}
	saved, err := s.styles.SaveCustomPreset(preset)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusCreated, saved)
}
