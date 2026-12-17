export const DEFAULT_REFERENCE_CONFIG = {
  max_style_images: 4,
  max_subject_images: 5,
  default_style_blend_mode: 'balanced',
  default_style_strength: 0.9,
  default_subject_strength: 0.75,
  default_dpi: 72,
  dpi_options: [72, 150, 300, 600],
  canvas_presets: [
    { id: '1_1', label: '1:1 — 1024×1024 (Square)', width: 1024, height: 1024 },
    { id: '2_3', label: '2:3 — 832×1216 (Portrait)', width: 832, height: 1216 },
    { id: '3_2', label: '3:2 — 1216×832 (Landscape)', width: 1216, height: 832 },
    { id: '3_4', label: '3:4 — 896×1152 (Print Poster)', width: 896, height: 1152 },
    { id: '4_3', label: '4:3 — 1152×896 (Classic Print)', width: 1152, height: 896 },
    { id: '9_16', label: '9:16 — 768×1344 (Vertical / Story)', width: 768, height: 1344 },
    { id: '16_9', label: '16:9 — 1344×768 (Widescreen)', width: 1344, height: 768 },
    { id: '21_9', label: '21:9 — 1536×640 (Cinematic)', width: 1536, height: 640 }
  ],
  cost: {
    encoder_ram_gb: 2.5,
    slot_ram_gb: 0.35,
    per_style_balanced_mult: 0.03,
    per_style_fusion_mult: 0.07,
    base_subject_mult: 0.15,
    per_masked_subject_mult: 0.18,
    hires_mult: 1.45,
    detailer_mult: 1.15,
    confirm_multiplier: 1.45,
    confirm_min_images: 3
  }
};

function computeSlotCount(totalRefs, subjects) {
  if (totalRefs === 0) return 0;
  if (subjects.length < 2) return 2;
  const hasFace = subjects.some(s => s.role === 'face');
  const hasObj = subjects.some(s => s.role === 'object');
  const hasAuto = subjects.some(s => !s.role || s.role === 'auto');
  const isMixed3Slot = (hasFace && hasObj) || (hasFace && hasAuto) || (hasObj && hasAuto);
  return isMixed3Slot ? 3 : 2;
}

function buildChannelsSummary(styleCount, styleBlendMode, subjectCount, isMasked, hiresEnabled, detailerEnabled) {
  const channels = [];
  if (styleCount > 0) {
    const modeLabel = styleCount > 1
      ? (styleBlendMode === 'fusion' ? 'Fusion' : 'Balanced')
      : 'Single';
    channels.push(`Style (${styleCount}, ${modeLabel})`);
  }
  if (subjectCount > 0) {
    channels.push(`Subjects (${subjectCount}${isMasked ? ', Masked' : ''})`);
  }
  if (hiresEnabled) channels.push('Hires.fix');
  if (detailerEnabled) channels.push('ADetailer');
  return channels;
}

function buildOptimizationTips({ styleCount, styleBlendMode, hiresEnabled, isMasked, batchCount, needsConfirm }) {
  const tips = [];
  if (styleCount >= 2 && styleBlendMode === 'fusion') {
    tips.push('Switch Multi-Style Blend Mode to Balanced Blend to trim per-step latency.');
  }
  if (hiresEnabled && isMasked) {
    tips.push('Disable Hires.fix for initial multi-subject composition drafts, then upscale winners.');
  }
  if (batchCount > 1 && needsConfirm) {
    tips.push(`Rendering Batch x${batchCount} repeats heavy encoding/attention steps for each image.`);
  }
  return tips;
}

export function estimateGenerationCost(input, costCfg = DEFAULT_REFERENCE_CONFIG.cost) {
  const cfg = { ...DEFAULT_REFERENCE_CONFIG.cost, ...(costCfg || {}) };
  const styleCount = Math.max(0, Number(input?.styleCount) || 0);
  const styleBlendMode = input?.styleBlendMode === 'fusion' ? 'fusion' : 'balanced';
  const subjects = Array.isArray(input?.subjectItems) ? input.subjectItems : [];
  const subjectCount = subjects.length;
  const totalRefs = styleCount + subjectCount;
  const hiresEnabled = Boolean(input?.hiresEnabled);
  const detailerEnabled = Boolean(input?.detailerEnabled);
  const batchCount = Math.max(1, Number(input?.batchCount) || 1);

  const slotCount = computeSlotCount(totalRefs, subjects);
  const isMasked = subjectCount >= 2;
  const extraRamGB = totalRefs === 0
    ? 0
    : Number((cfg.encoder_ram_gb + slotCount * cfg.slot_ram_gb).toFixed(1));

  let mult = 1.0;
  if (styleCount > 0) {
    mult += 0.12;
    if (styleCount > 1) {
      const perStyle = styleBlendMode === 'fusion' ? cfg.per_style_fusion_mult : cfg.per_style_balanced_mult;
      mult += (styleCount - 1) * perStyle;
    }
  }
  if (subjectCount > 0) {
    mult += cfg.base_subject_mult;
    if (subjectCount > 1) {
      mult += (subjectCount - 1) * cfg.per_masked_subject_mult;
    }
  }
  if (hiresEnabled) mult *= cfg.hires_mult;
  if (detailerEnabled) mult *= cfg.detailer_mult;

  const multiplier = Number(mult.toFixed(2));
  const needsConfirm = totalRefs > 0 && (
    totalRefs >= cfg.confirm_min_images ||
    isMasked ||
    multiplier >= cfg.confirm_multiplier
  );

  let tier = 'low';
  let tierLabel = 'Low';
  if (multiplier >= 1.75 || totalRefs >= 5) {
    tier = 'high';
    tierLabel = 'High';
  } else if (needsConfirm) {
    tier = 'moderate';
    tierLabel = 'Moderate';
  }

  return {
    totalRefs,
    styleCount,
    subjectCount,
    slotCount,
    isMasked,
    extraRamGB,
    multiplier,
    tier,
    tierLabel,
    channels: buildChannelsSummary(styleCount, styleBlendMode, subjectCount, isMasked, hiresEnabled, detailerEnabled),
    needsConfirm,
    tips: buildOptimizationTips({ styleCount, styleBlendMode, hiresEnabled, isMasked, batchCount, needsConfirm }),
    batchCount
  };
}
