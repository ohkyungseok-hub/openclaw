import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import type { ImageContent } from "@mariozechner/pi-ai";
import sharp from "sharp";
import {
  resolveAgentDir,
  resolveAgentEffectiveModelPrimary,
  resolveAgentWorkspaceDir,
  resolveDefaultAgentId,
} from "../../../src/agents/agent-scope.js";
import { DEFAULT_MODEL, DEFAULT_PROVIDER } from "../../../src/agents/defaults.js";
import { DEFAULT_IMAGE_MAX_BYTES } from "../../../src/agents/image-sanitization.js";
import { parseModelRef } from "../../../src/agents/model-selection.js";
import { resolveModel } from "../../../src/agents/pi-embedded-runner/model.js";
import { modelSupportsImages } from "../../../src/agents/pi-embedded-runner/run/images.js";
import { runEmbeddedPiAgent } from "../../../src/agents/pi-embedded.js";
import type { OpenClawConfig } from "../../../src/config/config.js";
import { createSubsystemLogger } from "../../../src/logging/subsystem.js";
import { loadWebMedia } from "../../../src/web/media.js";
import { fetchAndResizePexelsPhoto } from "./image-search.js";

const log = createSubsystemLogger("instagram-publisher/ai-prompt-post");

const POST_WIDTH = 1080;
const POST_HEIGHT = 1350;
const SAFE_BOTTOM = POST_HEIGHT - 135;
export const MAX_PROMPT_REFERENCE_IMAGES = 6;

type OutputFormat = "poster" | "cardnews";
type ParsePlanOptions = {
  expectedFormat?: OutputFormat;
  exactSlides?: number;
};

export type GeneratedInstagramPromptPosterPlan = {
  format: "poster";
  title: string;
  subtitle?: string;
  body?: string;
  badge?: string;
  cta?: string;
  postText: string;
  hashtags: string[];
  accentColor?: string;
};

export type GeneratedInstagramPromptCardSlide = {
  title: string;
  body?: string;
  badge?: string;
  cta?: string;
  photoKeywords?: string;
};

export type GeneratedInstagramPromptCardnewsPlan = {
  format: "cardnews";
  brandName?: string;
  slides: GeneratedInstagramPromptCardSlide[];
  postText: string;
  hashtags: string[];
  accentColor?: string;
};

export type GeneratedInstagramPromptPostPlan =
  | GeneratedInstagramPromptPosterPlan
  | GeneratedInstagramPromptCardnewsPlan;

export type GeneratedInstagramPromptPost = GeneratedInstagramPromptPostPlan & {
  imagePath: string;
  imagePaths: string[];
  outputDir: string;
  width: number;
  height: number;
};

const CARDNEWS_THEMES = [
  { background: "#F8F1E8", panel: "#FFF9F3", accent: "#E65A2E", ink: "#201A17" },
  { background: "#F5EFE6", panel: "#FFFBF6", accent: "#B84D22", ink: "#1F1A18" },
  { background: "#F2EADF", panel: "#FFF8F0", accent: "#8A3F1E", ink: "#1F1917" },
  { background: "#F7F2EA", panel: "#FFFDF9", accent: "#D66433", ink: "#231C18" },
] as const;

const META_COPY_PATTERNS = [
  /ai generated/i,
  /instagram creative/i,
  /instagram 4:5/i,
  /\b1080x1350\b/i,
  /\b4:5\b.*(?:safe|ratio|비율)/i,
  /카드뉴스 스타일/i,
  /캐러셀 스타일/i,
  /중앙에 배치/i,
  /안전하게 보이게/i,
  /safe area/i,
  /aspect ratio/i,
  /prompt/i,
  /지침/i,
  /제작 지침/i,
] as const;

function extractJsonCandidate(text: string): string | null {
  const fenced = text.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenced?.[1]) {
    return fenced[1].trim();
  }
  const start = text.indexOf("{");
  const end = text.lastIndexOf("}");
  if (start !== -1 && end !== -1 && end > start) {
    return text.slice(start, end + 1).trim();
  }
  return null;
}

function normalizeHashtags(values: unknown): string[] {
  const rawValues = Array.isArray(values)
    ? values
    : typeof values === "string"
      ? values.split(/[\s,\n]+/)
      : [];
  const seen = new Set<string>();
  const normalized: string[] = [];
  for (const entry of rawValues) {
    const trimmed = String(entry).trim();
    if (!trimmed) {
      continue;
    }
    const next = trimmed.startsWith("#") ? trimmed : `#${trimmed.replace(/^#+/, "")}`;
    if (seen.has(next)) {
      continue;
    }
    seen.add(next);
    normalized.push(next);
    if (normalized.length >= 10) {
      break;
    }
  }
  return normalized;
}

function sanitizeFileStem(raw: string): string {
  const sanitized = raw
    .replace(/[^\w.-]+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-|-$/g, "");
  return sanitized || "instagram-ai-post";
}

function escapeXml(value: string): string {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&apos;");
}

function wrapText(text: string, maxCharsPerLine: number, maxLines: number): string[] {
  const normalized = text.replace(/\s+/g, " ").trim();
  if (!normalized) {
    return [];
  }
  const words = normalized.split(" ");
  const lines: string[] = [];
  let current = "";
  for (const word of words) {
    const candidate = current ? `${current} ${word}` : word;
    if (candidate.length <= maxCharsPerLine) {
      current = candidate;
      continue;
    }
    if (current) {
      lines.push(current);
    }
    current = word;
    if (lines.length >= maxLines) {
      break;
    }
  }
  if (current && lines.length < maxLines) {
    lines.push(current);
  }
  if (lines.length > maxLines) {
    lines.length = maxLines;
  }
  if (lines.length === maxLines) {
    const lastIndex = lines.length - 1;
    if (lastIndex >= 0 && words.join(" ").length > lines.join(" ").length) {
      const last = lines[lastIndex] ?? "";
      lines[lastIndex] = `${last.slice(0, Math.max(0, maxCharsPerLine - 1))}...`;
    }
  }
  return lines;
}

function renderTextBlock(params: {
  lines: string[];
  x: number;
  y: number;
  fontSize: number;
  lineHeight: number;
  fill: string;
  fontWeight?: number | string;
  family?: string;
}) {
  if (!params.lines.length) {
    return "";
  }
  return [
    `<text x="${params.x}" y="${params.y}" fill="${params.fill}" font-size="${params.fontSize}" font-family="${params.family ?? "Arial, Apple SD Gothic Neo, Noto Sans KR, sans-serif"}" font-weight="${params.fontWeight ?? 700}">`,
    ...params.lines.map((line, index) => {
      const dy = index === 0 ? 0 : params.lineHeight;
      return `<tspan x="${params.x}" dy="${dy}">${escapeXml(line)}</tspan>`;
    }),
    "</text>",
  ].join("");
}

function normalizeAccentColor(value: unknown) {
  const trimmed = typeof value === "string" ? value.trim() : "";
  return /^#[0-9a-fA-F]{6}$/.test(trimmed) ? trimmed.toUpperCase() : "#D96234";
}

function normalizeNonEmptyString(value: unknown) {
  return typeof value === "string" && value.trim() ? value.trim() : undefined;
}

function inferRequestedFormat(contentPrompt: string): OutputFormat {
  return /(?:카드뉴스|card\s*news|carousel|캐러셀|슬라이드|[2-9]\s*장|10\s*장)/i.test(contentPrompt)
    ? "cardnews"
    : "poster";
}

function inferRequestedSlideCount(contentPrompt: string): number | undefined {
  const matches = [
    ...contentPrompt.matchAll(/(?:^|[^\d])(10|[1-9])\s*(?:장의?|장|개|slides?|페이지|pages?)/gi),
  ];
  const candidates = matches
    .map((match) => Number.parseInt(match[1] ?? "", 10))
    .filter((value) => Number.isFinite(value) && value >= 2 && value <= 10);
  if (!candidates.length) {
    return undefined;
  }
  return Math.max(...candidates);
}

function sanitizeConsumerFacingCopy(value: string | undefined): string | undefined {
  const trimmed = value?.trim();
  if (!trimmed) {
    return undefined;
  }
  const cleaned = trimmed
    .replace(/\*\*(.*?)\*\*/g, "$1")
    .replace(/__(.*?)__/g, "$1")
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line && !META_COPY_PATTERNS.some((pattern) => pattern.test(line)))
    .join("\n")
    .replace(/[ \t]+\n/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
  return cleaned || undefined;
}

function sanitizeHashtags(values: string[]): string[] {
  return values
    .map((entry) => entry.trim())
    .filter(
      (entry) =>
        entry &&
        !META_COPY_PATTERNS.some((pattern) => pattern.test(entry)) &&
        !/#?(?:4x5|1080x1350|safe|carouselstyle|prompt)/i.test(entry),
    );
}

function parsePosterPlan(parsed: Record<string, unknown>): GeneratedInstagramPromptPosterPlan {
  const title = sanitizeConsumerFacingCopy(
    typeof parsed.title === "string"
      ? parsed.title.trim()
      : typeof parsed.headline === "string"
        ? parsed.headline.trim()
        : "",
  );
  const postText = sanitizeConsumerFacingCopy(
    typeof parsed.postText === "string"
      ? parsed.postText.trim()
      : typeof parsed.caption === "string"
        ? parsed.caption.trim()
        : "",
  );
  const hashtags = sanitizeHashtags(normalizeHashtags(parsed.hashtags ?? parsed.tags));
  if (!title) {
    throw new Error("AI prompt-post response did not contain a title.");
  }
  if (!postText) {
    throw new Error("AI prompt-post response did not contain post text.");
  }
  return {
    format: "poster",
    title,
    ...(sanitizeConsumerFacingCopy(normalizeNonEmptyString(parsed.subtitle))
      ? { subtitle: sanitizeConsumerFacingCopy(normalizeNonEmptyString(parsed.subtitle)) }
      : {}),
    ...(sanitizeConsumerFacingCopy(normalizeNonEmptyString(parsed.body))
      ? { body: sanitizeConsumerFacingCopy(normalizeNonEmptyString(parsed.body)) }
      : {}),
    ...(sanitizeConsumerFacingCopy(normalizeNonEmptyString(parsed.badge))
      ? { badge: sanitizeConsumerFacingCopy(normalizeNonEmptyString(parsed.badge)) }
      : {}),
    ...(sanitizeConsumerFacingCopy(normalizeNonEmptyString(parsed.cta))
      ? { cta: sanitizeConsumerFacingCopy(normalizeNonEmptyString(parsed.cta)) }
      : {}),
    postText,
    hashtags,
    accentColor: normalizeAccentColor(parsed.accentColor),
  };
}

function parseCardnewsPlan(parsed: Record<string, unknown>): GeneratedInstagramPromptCardnewsPlan {
  const postText = sanitizeConsumerFacingCopy(
    typeof parsed.postText === "string"
      ? parsed.postText.trim()
      : typeof parsed.caption === "string"
        ? parsed.caption.trim()
        : "",
  );
  const hashtags = sanitizeHashtags(normalizeHashtags(parsed.hashtags ?? parsed.tags));
  const rawSlides = Array.isArray(parsed.slides) ? parsed.slides : [];
  const slides = rawSlides
    .filter((entry) => entry && typeof entry === "object" && !Array.isArray(entry))
    .map((entry) => {
      const value = entry as Record<string, unknown>;
      const title = sanitizeConsumerFacingCopy(
        typeof value.title === "string"
          ? value.title.trim()
          : typeof value.headline === "string"
            ? value.headline.trim()
            : "",
      );
      const photoKeywords = normalizeNonEmptyString(value.photoKeywords);
      return {
        title,
        ...(sanitizeConsumerFacingCopy(normalizeNonEmptyString(value.body))
          ? { body: sanitizeConsumerFacingCopy(normalizeNonEmptyString(value.body)) }
          : {}),
        ...(sanitizeConsumerFacingCopy(normalizeNonEmptyString(value.badge))
          ? { badge: sanitizeConsumerFacingCopy(normalizeNonEmptyString(value.badge)) }
          : {}),
        ...(sanitizeConsumerFacingCopy(normalizeNonEmptyString(value.cta))
          ? { cta: sanitizeConsumerFacingCopy(normalizeNonEmptyString(value.cta)) }
          : {}),
        ...(photoKeywords ? { photoKeywords } : {}),
      };
    })
    .filter((entry) => entry.title)
    .slice(0, 10);
  if (!slides.length) {
    throw new Error("AI prompt-post response did not contain card-news slides.");
  }
  if (!postText) {
    throw new Error("AI prompt-post response did not contain post text.");
  }
  return {
    format: "cardnews",
    ...(sanitizeConsumerFacingCopy(normalizeNonEmptyString(parsed.brandName))
      ? { brandName: sanitizeConsumerFacingCopy(normalizeNonEmptyString(parsed.brandName)) }
      : {}),
    slides,
    postText,
    hashtags,
    accentColor: normalizeAccentColor(parsed.accentColor),
  };
}

export function parseGeneratedInstagramPromptPostPlan(
  text: string,
  options: ParsePlanOptions = {},
): GeneratedInstagramPromptPostPlan {
  const raw = text.trim();
  if (!raw) {
    throw new Error("AI prompt-post response was empty.");
  }
  const jsonCandidate = extractJsonCandidate(raw);
  if (!jsonCandidate) {
    throw new Error("AI prompt-post response did not contain JSON.");
  }
  const parsed = JSON.parse(jsonCandidate) as Record<string, unknown>;
  const plan =
    Array.isArray(parsed.slides) && parsed.slides.length > 0
      ? parseCardnewsPlan(parsed)
      : parsed.format === "cardnews"
        ? parseCardnewsPlan(parsed)
        : parsePosterPlan(parsed);
  if (options.expectedFormat && plan.format !== options.expectedFormat) {
    throw new Error(
      `AI prompt-post response returned ${plan.format}, but ${options.expectedFormat} was requested.`,
    );
  }
  if (
    plan.format === "cardnews" &&
    options.exactSlides &&
    plan.slides.length !== options.exactSlides
  ) {
    throw new Error(
      `AI prompt-post response returned ${plan.slides.length} slides, but exactly ${options.exactSlides} are required.`,
    );
  }
  return plan;
}

function buildPromptPosterSvg(plan: GeneratedInstagramPromptPosterPlan): Buffer {
  const accentColor = normalizeAccentColor(plan.accentColor);
  const titleLines = wrapText(plan.title, 14, 3);
  const subtitleLines = wrapText(plan.subtitle ?? "", 26, 2);
  const bodyLines = wrapText(plan.body ?? "", 24, 5);
  const badge = (plan.badge?.trim() || "AI CREATIVE").toUpperCase();
  const cta = plan.cta?.trim() || "지금 확인해보세요";

  const svg = `
    <svg width="${POST_WIDTH}" height="${POST_HEIGHT}" viewBox="0 0 ${POST_WIDTH} ${POST_HEIGHT}" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#FFF8F2" />
          <stop offset="55%" stop-color="#FFFDFB" />
          <stop offset="100%" stop-color="#F5EEE8" />
        </linearGradient>
      </defs>
      <rect width="${POST_WIDTH}" height="${POST_HEIGHT}" fill="url(#bg)" />
      <circle cx="948" cy="220" r="180" fill="${accentColor}" opacity="0.12" />
      <circle cx="120" cy="1188" r="210" fill="${accentColor}" opacity="0.08" />
      <rect x="84" y="150" width="340" height="60" rx="30" fill="${accentColor}" />
      <text x="116" y="188" fill="#FFFFFF" font-size="28" font-family="Arial, Apple SD Gothic Neo, Noto Sans KR, sans-serif" font-weight="700">${escapeXml(badge)}</text>
      ${renderTextBlock({
        lines: titleLines,
        x: 84,
        y: 308,
        fontSize: 78,
        lineHeight: 92,
        fill: "#1F1917",
        fontWeight: 800,
      })}
      ${renderTextBlock({
        lines: subtitleLines,
        x: 84,
        y: 500,
        fontSize: 36,
        lineHeight: 48,
        fill: "#564941",
        fontWeight: 600,
      })}
      <rect x="84" y="616" width="912" height="392" rx="36" fill="#FFFFFF" opacity="0.92" />
      <rect x="84" y="616" width="16" height="392" rx="8" fill="${accentColor}" />
      ${renderTextBlock({
        lines: bodyLines,
        x: 136,
        y: 724,
        fontSize: 42,
        lineHeight: 60,
        fill: "#2C241F",
        fontWeight: 600,
      })}
      <rect x="136" y="1044" width="440" height="92" rx="46" fill="${accentColor}" />
      <text x="176" y="1102" fill="#FFFFFF" font-size="34" font-family="Arial, Apple SD Gothic Neo, Noto Sans KR, sans-serif" font-weight="700">${escapeXml(cta)}</text>
    </svg>
  `;
  return Buffer.from(svg);
}

function buildPromptCardnewsSlideSvg(params: {
  slide: GeneratedInstagramPromptCardSlide;
  index: number;
  total: number;
  brandName: string;
  accentColor?: string;
}): Buffer {
  const isThumbnail = params.index === 0;
  const theme = CARDNEWS_THEMES[params.index % CARDNEWS_THEMES.length] ?? CARDNEWS_THEMES[0];
  const accent = normalizeAccentColor(params.accentColor ?? theme.accent);
  const badgeText = (params.slide.badge?.trim() || params.brandName).toUpperCase();
  const titleLines = wrapText(params.slide.title, 14, 3);
  const bodyLines = wrapText(params.slide.body ?? "", 24, 7);
  const cta = params.slide.cta?.trim();
  const badgeWidth = Math.min(720, Math.max(220, badgeText.length * 20 + 54));
  const footerText = `${params.brandName} · CARD ${String(params.index + 1).padStart(2, "0")}`;

  const svg = `
    <svg width="${POST_WIDTH}" height="${POST_HEIGHT}" viewBox="0 0 ${POST_WIDTH} ${POST_HEIGHT}" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <linearGradient id="bg-${params.index}" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="${theme.background}" />
          <stop offset="100%" stop-color="#FFFFFF" />
        </linearGradient>
      </defs>
      <rect width="${POST_WIDTH}" height="${POST_HEIGHT}" fill="url(#bg-${params.index})" />
      <circle cx="980" cy="220" r="150" fill="${accent}" opacity="0.12" />
      <circle cx="112" cy="1190" r="186" fill="${accent}" opacity="0.08" />
      <rect x="90" y="150" width="${badgeWidth}" height="60" rx="30" fill="${accent}" />
      <text x="120" y="188" fill="#FFFFFF" font-size="28" font-family="Arial, Apple SD Gothic Neo, Noto Sans KR, sans-serif" font-weight="700">${escapeXml(badgeText)}</text>
      ${renderTextBlock({
        lines: titleLines,
        x: 96,
        y: 304,
        fontSize: isThumbnail ? 80 : 70,
        lineHeight: isThumbnail ? 92 : 84,
        fill: theme.ink,
        fontWeight: 800,
      })}
      <rect x="96" y="566" width="888" height="450" rx="36" fill="${theme.panel}" opacity="0.96" />
      <rect x="96" y="566" width="16" height="450" rx="8" fill="${accent}" />
      ${renderTextBlock({
        lines: bodyLines,
        x: 144,
        y: 666,
        fontSize: isThumbnail ? 44 : 40,
        lineHeight: isThumbnail ? 62 : 58,
        fill: "#3B2D27",
        fontWeight: 600,
      })}
      ${
        cta
          ? `
      <rect x="144" y="1044" width="420" height="90" rx="45" fill="${accent}" />
      <text x="182" y="1100" fill="#FFFFFF" font-size="${isThumbnail ? 38 : 34}" font-family="Arial, Apple SD Gothic Neo, Noto Sans KR, sans-serif" font-weight="700">${escapeXml(cta)}</text>
      `
          : ""
      }
      <text x="96" y="${SAFE_BOTTOM - 16}" fill="#6A5A51" font-size="24" font-family="Arial, Apple SD Gothic Neo, Noto Sans KR, sans-serif" font-weight="600">${escapeXml(footerText)}</text>
      <text x="984" y="${SAFE_BOTTOM - 16}" text-anchor="end" fill="${accent}" font-size="24" font-family="Arial, Apple SD Gothic Neo, Noto Sans KR, sans-serif" font-weight="700">${String(params.index + 1).padStart(2, "0")} / ${String(params.total).padStart(2, "0")}</text>
    </svg>
  `;
  return Buffer.from(svg);
}

/**
 * Photo-overlay slide: full-bleed background photo + large outlined Korean text on top.
 * Styled like broadcast subtitle cards (굵은 외곽선 자막 스타일).
 */
function buildPhotoOverlayCardnewsSlideSvg(params: {
  slide: GeneratedInstagramPromptCardSlide;
  index: number;
  total: number;
  brandName: string;
  photoBase64: string; // base64-encoded PNG, 1080×1350
}): Buffer {
  const isThumbnail = params.index === 0;
  const titleLines = wrapText(params.slide.title, isThumbnail ? 10 : 12, isThumbnail ? 4 : 3);
  const bodyLines = wrapText(params.slide.body ?? "", 20, 4);
  const cta = params.slide.cta?.trim();
  const footerText = params.brandName.toUpperCase();
  const cx = POST_WIDTH / 2;

  // Outlined text helper: renders text twice (stroke layer + fill layer) for reliable outline
  const outlinedText = (params: {
    lines: string[];
    x: number;
    y: number;
    fontSize: number;
    lineHeight: number;
    fillColor: string;
    strokeColor: string;
    strokeWidth: number;
    fontWeight?: string | number;
    anchor?: string;
  }) => {
    if (!params.lines.length) return "";
    const family = "Arial, Apple SD Gothic Neo, Noto Sans KR, sans-serif";
    const anchor = params.anchor ?? "middle";
    const weight = params.fontWeight ?? 900;
    const strokeLayer = params.lines
      .map(
        (line, i) =>
          `<text x="${params.x}" y="${params.y + i * params.lineHeight}" text-anchor="${anchor}" fill="${params.strokeColor}" stroke="${params.strokeColor}" stroke-width="${params.strokeWidth * 2}" stroke-linejoin="round" stroke-linecap="round" font-size="${params.fontSize}" font-family="${family}" font-weight="${weight}">${escapeXml(line)}</text>`,
      )
      .join("");
    const fillLayer = params.lines
      .map(
        (line, i) =>
          `<text x="${params.x}" y="${params.y + i * params.lineHeight}" text-anchor="${anchor}" fill="${params.fillColor}" font-size="${params.fontSize}" font-family="${family}" font-weight="${weight}">${escapeXml(line)}</text>`,
      )
      .join("");
    return strokeLayer + fillLayer;
  };

  // Thumbnail slide is title-first and anchored in the lower 35~45% area.
  const renderBody = !isThumbnail && bodyLines.length > 0;
  const renderCta = !isThumbnail && Boolean(cta);
  const textAreaTop = isThumbnail ? POST_HEIGHT * 0.58 : POST_HEIGHT * 0.52;
  const textAreaBottom = POST_HEIGHT - 86;
  const titleFontSize = isThumbnail ? 102 : 88;
  const titleLineHeight = isThumbnail ? 112 : 100;
  const bodyLineHeight = 60;
  const titleBlockHeight = titleLines.length * titleLineHeight;
  const bodyBlockHeight = renderBody ? bodyLines.length * bodyLineHeight : 0;
  const ctaBlockHeight = renderCta ? 52 : 0;
  const gapAfterTitle = renderBody ? 30 : 0;
  const gapAfterBody = renderCta ? 50 : 0;
  const textBlockHeight =
    titleBlockHeight + gapAfterTitle + bodyBlockHeight + gapAfterBody + ctaBlockHeight;
  const titleY = Math.max(
    textAreaTop + titleFontSize,
    textAreaBottom - textBlockHeight + titleFontSize,
  );
  const bodyY = titleY + titleBlockHeight + 30;
  const ctaY = bodyY + bodyBlockHeight + 50;

  const svg = `
    <svg width="${POST_WIDTH}" height="${POST_HEIGHT}" viewBox="0 0 ${POST_WIDTH} ${POST_HEIGHT}" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">
      <!-- Background photo -->
      <image x="0" y="0" width="${POST_WIDTH}" height="${POST_HEIGHT}" href="data:image/png;base64,${params.photoBase64}" preserveAspectRatio="xMidYMid slice" />
      <!-- Dark gradient overlay -->
      <defs>
        <linearGradient id="overlay-${params.index}" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#000000" stop-opacity="0.0" />
          <stop offset="${isThumbnail ? "55%" : "40%"}" stop-color="#000000" stop-opacity="${isThumbnail ? "0.0" : "0.45"}" />
          <stop offset="${isThumbnail ? "76%" : "70%"}" stop-color="#000000" stop-opacity="${isThumbnail ? "0.62" : "0.62"}" />
          <stop offset="100%" stop-color="#000000" stop-opacity="${isThumbnail ? "0.90" : "0.78"}" />
        </linearGradient>
      </defs>
      <rect width="${POST_WIDTH}" height="${POST_HEIGHT}" fill="url(#overlay-${params.index})" />
      <!-- Title text with outline -->
      ${outlinedText({
        lines: titleLines,
        x: cx,
        y: titleY,
        fontSize: titleFontSize,
        lineHeight: titleLineHeight,
        fillColor: "#FFFFFF",
        strokeColor: "#000000",
        strokeWidth: isThumbnail ? 12 : 10,
        fontWeight: 900,
      })}
      ${
        renderBody
          ? `<!-- Body text with outline -->
      ${outlinedText({
        lines: bodyLines,
        x: cx,
        y: bodyY,
        fontSize: 46,
        lineHeight: bodyLineHeight,
        fillColor: "#FFFFFF",
        strokeColor: "#000000",
        strokeWidth: 5,
        fontWeight: 700,
      })}`
          : ""
      }
      ${
        renderCta && cta
          ? outlinedText({
              lines: [cta],
              x: cx,
              y: ctaY,
              fontSize: 40,
              lineHeight: 52,
              fillColor: "#FFE066",
              strokeColor: "#000000",
              strokeWidth: 5,
              fontWeight: 800,
            })
          : ""
      }
      ${
        !isThumbnail
          ? `<!-- Brand + slide counter at top -->
      <text x="54" y="68" fill="#FFFFFF" stroke="#000000" stroke-width="4" stroke-linejoin="round" font-size="30" font-family="Arial, Apple SD Gothic Neo, Noto Sans KR, sans-serif" font-weight="800">${escapeXml(footerText)}</text>
      <text x="54" y="68" fill="#FFFFFF" font-size="30" font-family="Arial, Apple SD Gothic Neo, Noto Sans KR, sans-serif" font-weight="800">${escapeXml(footerText)}</text>
      <text x="${POST_WIDTH - 54}" y="68" text-anchor="end" fill="#FFFFFF" stroke="#000000" stroke-width="4" stroke-linejoin="round" font-size="30" font-family="Arial, Apple SD Gothic Neo, Noto Sans KR, sans-serif" font-weight="700">${String(params.index + 1).padStart(2, "0")} / ${String(params.total).padStart(2, "0")}</text>
      <text x="${POST_WIDTH - 54}" y="68" text-anchor="end" fill="#FFFFFF" font-size="30" font-family="Arial, Apple SD Gothic Neo, Noto Sans KR, sans-serif" font-weight="700">${String(params.index + 1).padStart(2, "0")} / ${String(params.total).padStart(2, "0")}</text>`
          : ""
      }
    </svg>
  `;
  return Buffer.from(svg);
}

async function createPromptOutputDir(params: {
  workspaceDir?: string;
  outputDir?: string;
  slugBase: string;
  contentPrompt: string;
  plan: GeneratedInstagramPromptPostPlan;
  referenceImagePaths?: string[];
}) {
  const outputDir = path.resolve(
    params.workspaceDir?.trim() || process.cwd(),
    params.outputDir?.trim() ||
      path.join("content", "generated", "ai-instagram-posts", `${params.slugBase}-${Date.now()}`),
  );
  await fs.mkdir(outputDir, { recursive: true });
  const writes = [
    fs.writeFile(path.join(outputDir, "prompt.txt"), `${params.contentPrompt.trim()}\n`, "utf8"),
    fs.writeFile(
      path.join(outputDir, "plan.json"),
      `${JSON.stringify(params.plan, null, 2)}\n`,
      "utf8",
    ),
  ];
  if ((params.referenceImagePaths?.length ?? 0) > 0) {
    writes.push(
      fs.writeFile(
        path.join(outputDir, "reference-images.json"),
        `${JSON.stringify(params.referenceImagePaths, null, 2)}\n`,
        "utf8",
      ),
    );
  }
  await Promise.all(writes);
  return outputDir;
}

async function renderPosterPlan(params: {
  plan: GeneratedInstagramPromptPosterPlan;
  workspaceDir?: string;
  outputDir?: string;
  contentPrompt: string;
  referenceImagePaths?: string[];
}): Promise<GeneratedInstagramPromptPost> {
  const slugBase = sanitizeFileStem(params.plan.title.slice(0, 32));
  const outputDir = await createPromptOutputDir({
    workspaceDir: params.workspaceDir,
    outputDir: params.outputDir,
    slugBase,
    contentPrompt: params.contentPrompt,
    plan: params.plan,
    referenceImagePaths: params.referenceImagePaths,
  });
  const imagePath = path.join(outputDir, `${slugBase}.png`);
  await sharp(buildPromptPosterSvg(params.plan)).png().toFile(imagePath);
  return {
    ...params.plan,
    imagePath,
    imagePaths: [imagePath],
    outputDir,
    width: POST_WIDTH,
    height: POST_HEIGHT,
  };
}

async function renderCardnewsPlan(params: {
  plan: GeneratedInstagramPromptCardnewsPlan;
  workspaceDir?: string;
  outputDir?: string;
  contentPrompt: string;
  referenceImagePaths?: string[];
  pexelsApiKey?: string;
}): Promise<GeneratedInstagramPromptPost> {
  const titleSeed = params.plan.slides[0]?.title ?? params.plan.brandName ?? "instagram-cardnews";
  const slugBase = sanitizeFileStem(titleSeed.slice(0, 32));
  const outputDir = await createPromptOutputDir({
    workspaceDir: params.workspaceDir,
    outputDir: params.outputDir,
    slugBase,
    contentPrompt: params.contentPrompt,
    plan: params.plan,
    referenceImagePaths: params.referenceImagePaths,
  });
  const brandName = params.plan.brandName?.trim() || "AI Cardnews";
  const usePhotoOverlay = Boolean(params.pexelsApiKey);

  const imagePaths: string[] = [];
  for (const [index, slide] of params.plan.slides.entries()) {
    const imagePath = path.join(
      outputDir,
      `${slugBase}-card-${String(index + 1).padStart(2, "0")}.png`,
    );

    if (usePhotoOverlay && params.pexelsApiKey) {
      // Try photo overlay; fall back to colored background on failure
      try {
        // Use AI-generated keywords if available, otherwise derive from slide content
        const keywords =
          slide.photoKeywords?.trim() ||
          `${slide.title} ${slide.body ?? ""}`.replace(/\s+/g, " ").trim().slice(0, 60);
        const photo = await fetchAndResizePexelsPhoto(params.pexelsApiKey, keywords);
        if (photo) {
          await sharp(
            buildPhotoOverlayCardnewsSlideSvg({
              slide,
              index,
              total: params.plan.slides.length,
              brandName,
              photoBase64: photo.base64,
            }),
          )
            .png()
            .toFile(imagePath);
          imagePaths.push(imagePath);
          continue;
        }
      } catch (err) {
        log.warn(
          `Photo overlay failed for slide ${index + 1}, falling back to colored background: ${String(err instanceof Error ? err.message : err)}`,
        );
      }
    }

    await sharp(
      buildPromptCardnewsSlideSvg({
        slide,
        index,
        total: params.plan.slides.length,
        brandName,
        accentColor: params.plan.accentColor,
      }),
    )
      .png()
      .toFile(imagePath);
    imagePaths.push(imagePath);
  }
  return {
    ...params.plan,
    imagePath: imagePaths[0] ?? "",
    imagePaths,
    outputDir,
    width: POST_WIDTH,
    height: POST_HEIGHT,
  };
}

export async function renderInstagramPromptPostPlan(params: {
  plan: GeneratedInstagramPromptPostPlan;
  workspaceDir?: string;
  outputDir?: string;
  contentPrompt: string;
  referenceImagePaths?: string[];
  pexelsApiKey?: string;
}): Promise<GeneratedInstagramPromptPost> {
  if (params.plan.format === "cardnews") {
    return await renderCardnewsPlan({
      plan: params.plan,
      workspaceDir: params.workspaceDir,
      outputDir: params.outputDir,
      contentPrompt: params.contentPrompt,
      referenceImagePaths: params.referenceImagePaths,
      pexelsApiKey: params.pexelsApiKey,
    });
  }
  return await renderPosterPlan({
    plan: params.plan,
    workspaceDir: params.workspaceDir,
    outputDir: params.outputDir,
    contentPrompt: params.contentPrompt,
    referenceImagePaths: params.referenceImagePaths,
  });
}

function buildReferenceImageGuidance(referenceImageCount: number): string[] {
  if (referenceImageCount <= 0) {
    return [];
  }
  return [
    `There ${referenceImageCount === 1 ? "is" : "are"} ${referenceImageCount} attached reference image${referenceImageCount === 1 ? "" : "s"}.`,
    "- Use the attached images only as visual references for subject matter, composition, palette, styling, or mood when they fit the brief.",
    "- Do not describe hidden details or claim facts that are visible only in the reference images unless the brief also supports them.",
    "- If the brief conflicts with the reference images, follow the brief.",
  ];
}

function buildGenerationPrompt(
  contentPrompt: string,
  format: OutputFormat,
  requestedSlides?: number,
  referenceImageCount = 0,
  usePhotoBackground = false,
) {
  const referenceGuidance = buildReferenceImageGuidance(referenceImageCount);
  if (format === "cardnews") {
    const exactSlideCount = Number.isFinite(requestedSlides)
      ? Math.max(2, Math.min(10, requestedSlides))
      : 4;
    const slideShape = usePhotoBackground
      ? '{"title":"...","body":"...","cta":"...","photoKeywords":"english search keywords for background photo"}'
      : '{"title":"...","body":"...","badge":"...","cta":"..."}';
    const photoRule = usePhotoBackground
      ? '- Each slide must include `photoKeywords`: 3 to 5 English words describing a compelling background photo for that slide\'s content (e.g. "newborn baby hospital delivery room").'
      : "";
    return [
      "Create a 4:5 Instagram card-news carousel plan and caption.",
      `Use only this brief: ${JSON.stringify(contentPrompt)}.`,
      ...referenceGuidance,
      `Return JSON only with this exact shape: {"format":"cardnews","brandName":"...","slides":[${slideShape}],"postText":"...","hashtags":["#tag1","#tag2"],"accentColor":"#RRGGBB"}.`,
      "Rules:",
      `- Return exactly ${exactSlideCount} slides.`,
      "- Each slide title should be short and impactful (under 20 characters).",
      "- Each slide body should be 1 to 3 short lines.",
      "- Use `cta` mainly on the last slide.",
      photoRule,
      "- All titles, bodies, badges, CTA text, postText, and hashtags must be consumer-facing copy only.",
      "- Never mention design directions, slide count, layout instructions, prompt text, AI generation, safe area, canvas size, or aspect ratio.",
      "- `postText` must not include hashtags.",
      "- `hashtags` must contain 3 to 8 short hashtags.",
      "- `accentColor` must be a single hex color like #D96234.",
      "- Do not add markdown fences or any keys other than the specified keys.",
    ]
      .filter(Boolean)
      .join("\n");
  }
  return [
    "Create a single-image Instagram promotional poster plan and caption for a 4:5 canvas.",
    `Use only this brief: ${JSON.stringify(contentPrompt)}.`,
    ...referenceGuidance,
    'Return JSON only with this exact shape: {"format":"poster","title":"...","subtitle":"...","body":"...","badge":"...","cta":"...","postText":"...","hashtags":["#tag1","#tag2"],"accentColor":"#RRGGBB"}.',
    "Rules:",
    "- `title` should be short and bold, suitable for a poster headline.",
    "- `subtitle` is optional and should be 1 short line.",
    "- `body` should be 2 to 5 short lines of promotional copy.",
    "- `badge` should be 1 to 3 words.",
    "- `cta` should be a short action phrase.",
    "- All returned copy must be consumer-facing promotional text only.",
    "- Never mention design directions, prompt text, AI generation, safe area, canvas size, or aspect ratio.",
    "- `postText` must not include hashtags.",
    "- `hashtags` must contain 3 to 8 short hashtags.",
    "- `accentColor` must be a single hex color like #D96234.",
    "- Do not add markdown fences or any keys other than the specified keys.",
  ].join("\n");
}

function normalizeReferenceImagePaths(referenceImagePaths?: string[]): string[] {
  const deduped: string[] = [];
  const seen = new Set<string>();
  for (const entry of referenceImagePaths ?? []) {
    const trimmed = entry.trim();
    if (!trimmed || seen.has(trimmed)) {
      continue;
    }
    seen.add(trimmed);
    deduped.push(trimmed);
  }
  if (deduped.length > MAX_PROMPT_REFERENCE_IMAGES) {
    throw new Error(`You can attach up to ${MAX_PROMPT_REFERENCE_IMAGES} reference images.`);
  }
  return deduped;
}

async function loadReferenceImages(params: {
  cfg: OpenClawConfig;
  workspaceDir: string;
  agentDir: string;
  provider: string;
  model: string;
  referenceImagePaths?: string[];
}): Promise<{
  referenceImagePaths: string[];
  images: ImageContent[];
}> {
  const referenceImagePaths = normalizeReferenceImagePaths(params.referenceImagePaths);
  if (referenceImagePaths.length === 0) {
    return { referenceImagePaths, images: [] };
  }

  const resolvedModel = resolveModel(params.provider, params.model, params.agentDir, params.cfg);
  if (!resolvedModel.model) {
    throw new Error(resolvedModel.error ?? `Unknown model: ${params.provider}/${params.model}`);
  }
  if (!modelSupportsImages(resolvedModel.model)) {
    throw new Error(
      "The current AI model does not support reference images. Switch the default agent model to a vision-capable model or remove the attached references.",
    );
  }

  const images: ImageContent[] = [];
  for (const referenceImagePath of referenceImagePaths) {
    try {
      const media = await loadWebMedia(referenceImagePath, {
        maxBytes: DEFAULT_IMAGE_MAX_BYTES,
        localRoots: [path.dirname(referenceImagePath)],
      });
      if (media.kind !== "image") {
        throw new Error("reference file is not an image");
      }
      images.push({
        type: "image",
        data: media.buffer.toString("base64"),
        mimeType: media.contentType ?? "image/jpeg",
      });
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      throw new Error(`Failed to load reference image ${referenceImagePath}: ${message}`);
    }
  }

  return { referenceImagePaths, images };
}

export async function generateInstagramPromptPostViaLLM(params: {
  cfg: OpenClawConfig;
  contentPrompt: string;
  workspaceDir?: string;
  outputDir?: string;
  timeoutMs?: number;
  referenceImagePaths?: string[];
  pexelsApiKey?: string;
}): Promise<GeneratedInstagramPromptPost> {
  const promptBrief = params.contentPrompt.trim();
  if (!promptBrief) {
    throw new Error("contentPrompt required for prompt-only generation.");
  }
  const usePhotoBackground = Boolean(params.pexelsApiKey?.trim());

  let tempDir: string | null = null;
  try {
    const requestedFormat = inferRequestedFormat(promptBrief);
    const requestedSlides =
      requestedFormat === "cardnews" ? (inferRequestedSlideCount(promptBrief) ?? 4) : undefined;
    const agentId = resolveDefaultAgentId(params.cfg);
    const workspaceDir = resolveAgentWorkspaceDir(params.cfg, agentId);
    const agentDir = resolveAgentDir(params.cfg, agentId);
    tempDir = await fs.mkdtemp(path.join(os.tmpdir(), "openclaw-instagram-prompt-post-"));
    const sessionFile = path.join(tempDir, "session.jsonl");

    const modelRef = resolveAgentEffectiveModelPrimary(params.cfg, agentId);
    const parsedModel = modelRef ? parseModelRef(modelRef, DEFAULT_PROVIDER) : null;
    const provider = parsedModel?.provider ?? DEFAULT_PROVIDER;
    const model = parsedModel?.model ?? DEFAULT_MODEL;
    const referenceImages = await loadReferenceImages({
      cfg: params.cfg,
      workspaceDir,
      agentDir,
      provider,
      model,
      referenceImagePaths: params.referenceImagePaths,
    });

    let lastError: unknown = null;
    for (let attempt = 0; attempt < 3; attempt += 1) {
      const result = await runEmbeddedPiAgent({
        sessionId: `instagram-prompt-post-${Date.now()}-${attempt}`,
        sessionKey: "temp:instagram-prompt-post",
        agentId,
        sessionFile,
        workspaceDir,
        agentDir,
        config: params.cfg,
        prompt: buildGenerationPrompt(
          promptBrief,
          requestedFormat,
          requestedSlides,
          referenceImages.referenceImagePaths.length,
          usePhotoBackground,
        ),
        ...(referenceImages.images.length > 0 ? { images: referenceImages.images } : {}),
        provider,
        model,
        thinkLevel: "low",
        disableTools: true,
        timeoutMs: params.timeoutMs ?? 90_000,
        runId: `instagram-prompt-post-${Date.now()}-${attempt}`,
        bootstrapContextMode: "lightweight",
        bootstrapContextRunKind: "cron",
        suppressToolErrorWarnings: true,
      });

      const text = result.payloads?.find((payload) => payload.text?.trim())?.text?.trim();
      if (!text) {
        lastError = new Error("AI prompt-post generation returned no text.");
        continue;
      }

      try {
        const plan = parseGeneratedInstagramPromptPostPlan(text, {
          expectedFormat: requestedFormat,
          exactSlides: requestedSlides,
        });
        return await renderInstagramPromptPostPlan({
          plan,
          workspaceDir: params.workspaceDir,
          outputDir: params.outputDir,
          contentPrompt: promptBrief,
          referenceImagePaths: referenceImages.referenceImagePaths,
          pexelsApiKey: params.pexelsApiKey,
        });
      } catch (error) {
        lastError = error;
      }
    }
    throw lastError instanceof Error ? lastError : new Error("AI prompt-post generation failed.");
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    log.error(`AI prompt-post generation failed: ${message}`);
    throw error;
  } finally {
    if (tempDir) {
      await fs.rm(tempDir, { recursive: true, force: true }).catch(() => {});
    }
  }
}
