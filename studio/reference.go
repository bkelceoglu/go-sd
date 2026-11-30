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
)

type stagedReferences struct {
	stylePath   string
	subjectPath string
}

func hasReferenceImages(req GenerationRequest) bool {
	return strings.TrimSpace(req.StyleImageData) != "" || strings.TrimSpace(req.SubjectImageData) != ""
}

func stageReferenceImages(req GenerationRequest, maxUploadMB int) (stagedReferences, func(), error) {
	maxBytes := int64(cmp.Or(maxUploadMB, 15)) * 1024 * 1024
	var staged stagedReferences
	created := []string{}
	cleanup := func() {
		for _, p := range created {
			_ = os.Remove(p)
		}
	}

	if strings.TrimSpace(req.StyleImageData) != "" {
		path, err := decodeAndStageTempImage(req.StyleImageData, "gosd_style_*.img", maxBytes)
		if err != nil {
			cleanup()
			return stagedReferences{}, func() {}, fmt.Errorf("style reference image: %w", err)
		}
		staged.stylePath = path
		created = append(created, path)
	}
	if strings.TrimSpace(req.SubjectImageData) != "" {
		path, err := decodeAndStageTempImage(req.SubjectImageData, "gosd_subject_*.img", maxBytes)
		if err != nil {
			cleanup()
			return stagedReferences{}, func() {}, fmt.Errorf("subject reference image: %w", err)
		}
		staged.subjectPath = path
		created = append(created, path)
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
