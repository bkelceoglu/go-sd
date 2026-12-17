package studio

import (
	"bytes"
	"cmp"
	"encoding/base64"
	"errors"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"os"
	"strings"

	"github.com/bkelceoglu/go-sd/config"
	"github.com/bkelceoglu/go-sd/engine"
)

type stagedReferences struct {
	stylePath   string
	styleRefs   []engine.StyleRefSpec
	subjectPath string
	subjectRefs []engine.SubjectRefSpec
}

func hasReferenceImages(req GenerationRequest) bool {
	return len(collectStyleInputs(req)) > 0 || len(collectSubjectInputs(req, 0.75)) > 0
}

func collectStyleInputs(req GenerationRequest) []StyleImageInput {
	if len(req.StyleImages) > 0 {
		out := make([]StyleImageInput, 0, len(req.StyleImages))
		for _, item := range req.StyleImages {
			if strings.TrimSpace(item.Data) == "" {
				continue
			}
			w := item.Weight
			if w <= 0 {
				w = 1.0
			}
			w = min(max(w, 0.05), 1.0)
			out = append(out, StyleImageInput{Data: item.Data, Weight: w})
		}
		return out
	}
	if strings.TrimSpace(req.StyleImageData) != "" {
		return []StyleImageInput{{Data: req.StyleImageData, Weight: 1.0}}
	}
	return nil
}

func normalizeSubjectRole(raw string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "face":
		return "face"
	case "object":
		return "object"
	default:
		return "auto"
	}
}

func normalizeSubjectRegion(raw string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "left", "right", "center", "top_left", "top_right", "full":
		return strings.ToLower(strings.TrimSpace(raw))
	default:
		return "auto"
	}
}

func collectSubjectInputs(req GenerationRequest, defaultStrength float64) []SubjectImageInput {
	fallbackStrength := cmp.Or(req.SubjectStrength, defaultStrength, 0.75)
	if len(req.SubjectImages) > 0 {
		out := make([]SubjectImageInput, 0, len(req.SubjectImages))
		for _, item := range req.SubjectImages {
			if strings.TrimSpace(item.Data) == "" {
				continue
			}
			s := min(max(cmp.Or(item.Strength, fallbackStrength), 0.20), 1.20)
			out = append(out, SubjectImageInput{
				Data:     item.Data,
				Strength: s,
				Role:     normalizeSubjectRole(item.Role),
				Region:   normalizeSubjectRegion(item.Region),
			})
		}
		return out
	}
	if strings.TrimSpace(req.SubjectImageData) != "" {
		return []SubjectImageInput{{
			Data:     req.SubjectImageData,
			Strength: min(max(fallbackStrength, 0.20), 1.20),
			Role:     "auto",
			Region:   "auto",
		}}
	}
	return nil
}

func normalizeStyleBlendMode(requested, fallback string) string {
	switch strings.ToLower(strings.TrimSpace(requested)) {
	case "fusion":
		return "fusion"
	case "balanced":
		return "balanced"
	}
	if strings.ToLower(strings.TrimSpace(fallback)) == "fusion" {
		return "fusion"
	}
	return "balanced"
}

func stageReferenceImages(req GenerationRequest, cfg config.IPAdapter) (stagedReferences, func(), error) {
	maxBytes := int64(cmp.Or(cfg.MaxUploadMB, 15)) * 1024 * 1024
	maxStyles := cmp.Or(cfg.MaxStyleImages, 4)
	styleInputs := collectStyleInputs(req)
	if len(styleInputs) > maxStyles {
		return stagedReferences{}, func() {}, fmt.Errorf("too many style reference images (max %d)", maxStyles)
	}
	maxSubjects := cmp.Or(cfg.MaxSubjectImages, 5)
	subjectInputs := collectSubjectInputs(req, cmp.Or(cfg.DefaultSubjectStrength, 0.75))
	if len(subjectInputs) > maxSubjects {
		return stagedReferences{}, func() {}, fmt.Errorf("too many subject reference images (max %d)", maxSubjects)
	}

	var staged stagedReferences
	created := []string{}
	cleanup := func() {
		for _, p := range created {
			_ = os.Remove(p)
		}
	}

	for _, item := range styleInputs {
		path, err := decodeAndStageTempImage(item.Data, "gosd_style_*.img", maxBytes)
		if err != nil {
			cleanup()
			return stagedReferences{}, func() {}, fmt.Errorf("style reference image: %w", err)
		}
		created = append(created, path)
		staged.styleRefs = append(staged.styleRefs, engine.StyleRefSpec{Path: path, Weight: item.Weight})
	}
	if len(staged.styleRefs) > 0 {
		staged.stylePath = staged.styleRefs[0].Path
	}

	for _, item := range subjectInputs {
		path, err := decodeAndStageTempImage(item.Data, "gosd_subject_*.img", maxBytes)
		if err != nil {
			cleanup()
			return stagedReferences{}, func() {}, fmt.Errorf("subject reference image: %w", err)
		}
		created = append(created, path)
		staged.subjectRefs = append(staged.subjectRefs, engine.SubjectRefSpec{
			Path:     path,
			Strength: item.Strength,
			Role:     item.Role,
			Region:   item.Region,
		})
	}
	if len(staged.subjectRefs) > 0 {
		staged.subjectPath = staged.subjectRefs[0].Path
	}
	return staged, cleanup, nil
}

func decodeAndStageTempImage(dataURI, pattern string, maxBytes int64) (string, error) {
	rawBase64 := stripDataURIPrefix(dataURI)
	decoded, err := base64.StdEncoding.DecodeString(rawBase64)
	if err != nil {
		return "", errors.New("invalid base64 image encoding")
	}
	if int64(len(decoded)) > maxBytes {
		return "", fmt.Errorf("image exceeds maximum size of %d MB", maxBytes/(1024*1024))
	}
	if err := validateDecodedImage(decoded); err != nil {
		return "", err
	}
	return writeTempBytes(pattern, decoded)
}

func stripDataURIPrefix(input string) string {
	trimmed := strings.TrimSpace(input)
	if _, payload, ok := strings.Cut(trimmed, ","); ok && strings.HasPrefix(trimmed, "data:") {
		return payload
	}
	return trimmed
}

func validateDecodedImage(data []byte) error {
	cfg, _, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil || cfg.Width <= 0 || cfg.Height <= 0 {
		return errors.New("unsupported or corrupted image format (use JPEG or PNG)")
	}
	return nil
}

func writeTempBytes(pattern string, data []byte) (string, error) {
	tmp, err := os.CreateTemp("", pattern)
	if err != nil {
		return "", fmt.Errorf("creating temporary file: %w", err)
	}
	name := tmp.Name()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		_ = os.Remove(name)
		return "", fmt.Errorf("writing temporary file: %w", err)
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(name)
		return "", err
	}
	return name, nil
}
