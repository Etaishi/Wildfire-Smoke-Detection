"""Streamlit interface for the wildfire smoke detection models."""

import base64
import os
import tempfile
import time
from functools import partial
from html import escape

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection.retinanet import RetinaNetClassificationHead
from torchvision.transforms import functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_CONFIGS = {
    "RetinaNet": {
        "path": "model_retinanet.pt",
        "num_classes": 2,
        "description": "RetinaNet, ResNet-50 FPN",
        "color": "#FF6B35",
    },
    "Baseline Model": {
        "path": "model_baseline.pt",
        "num_classes": 2,
        "description": "Faster R-CNN, ResNet-50 FPN",
        "color": "#00C9FF",
    },
}

COMPARE_OPTION = "Compare both"
MODEL_OPTIONS = list(MODEL_CONFIGS.keys()) + [COMPARE_OPTION]

BENCHMARK_WARMUP_RUNS = 2 if DEVICE.type == "cuda" else 1
BENCHMARK_TIMED_RUNS = 6 if DEVICE.type == "cuda" else 3

DETECTED_ARCH = {}

PHOTO_TYPES = ["jpg", "jpeg", "png", "bmp"]
VIDEO_TYPES = ["mp4", "avi", "mov", "mkv"]
SOURCE_TYPES = PHOTO_TYPES + VIDEO_TYPES
SOURCE_LABEL = "Upload a JPG, PNG, BMP, MP4, AVI, MOV or MKV file"

TOKEN_BACKGROUND_BGR = (15, 10, 10)
TOKEN_TEXT_ON_ACCENT_BGR = (8, 18, 26)

CHUNK_FRAMES = 24
CHUNK_SECONDS = 1.5
LABEL_LIMIT = 8

def checkpoint_path(cfg):
    """Resolve a checkpoint filename next to this script, not the process CWD."""
    return os.path.join(SCRIPT_DIR, cfg["path"])

def checkpoint_status(cfg):
    """Return the status text and color for a checkpoint."""
    if os.path.exists(checkpoint_path(cfg)):
        return "", "#4CAF50"
    return "File not found", "#F44336"

def _source_kind(uploaded):
    """Infer photo/video from the uploaded file name."""
    if uploaded is None:
        return None
    extension = os.path.splitext(getattr(uploaded, "name", ""))[1]
    return "video" if extension.lower().lstrip(".") in VIDEO_TYPES else "image"

def _detect_arch(state):
    """Infer the architecture from the keys of a checkpoint state dict."""
    keys = set(state.keys())

    if any(k.startswith("rpn.") or k.startswith("roi_heads.") for k in keys):
        arch = "fasterrcnn"
    else:
        arch = "retinanet"

    probe = "backbone.fpn.inner_blocks.0.0.weight"
    extra_fpn_layer = False
    if probe in state:
        extra_fpn_layer = state[probe].shape[1] == 256

    has_bn = any(
        "classification_head.conv" in k and "running_mean" in k for k in keys
    )

    return {
        "arch": arch,
        "backbone": "resnet50",
        "has_bn": has_bn,
        "extra_fpn_layer": extra_fpn_layer,
    }

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&display=swap');

:root {
    --background: #0A0A0F;
    --surface: #13131A;
    --surface-raised: #1A1A24;
    --border: #2A2A3A;
    --border-strong: #66667F;
    --text-primary: #F0EDE8;
    --text-muted: #8A8A9E;
    --text-on-accent: #1A1208;
    --accent: #FF6B35;
    --accent-strong: #FF4500;
    --accent-glow: #FF6B3566;
    --model-retinanet: #FF6B35;
    --model-baseline: #00C9FF;
    --success: #4CAF50;
    --danger: #F44336;
    --warning: #FFB020;
    --radius-sm: 4px;
    --radius-md: 6px;
    --radius-lg: 10px;
    --radius-full: 9999px;
    --space-1: 4px;
    --space-2: 8px;
    --space-3: 12px;
    --space-4: 16px;
    --space-5: 20px;
    --space-6: 24px;
    --space-7: 32px;
    --space-8: 48px;
}

html, body, [data-testid="stApp"] {
    background-color: var(--background) !important;
    color: var(--text-primary) !important;
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif !important;
    font-size: 1rem;
}

[data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background: var(--background) !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
    height: 0 !important;
    min-height: 0 !important;
    padding: 0 !important;
}

body:has([data-testid="stSidebar"][aria-expanded="false"]) [data-testid="stHeader"] {
    height: 2.5rem !important;
    min-height: 2.5rem !important;
}

[data-testid="stToolbar"] {
    background: transparent !important;
}

[data-testid="stMainBlockContainer"] {
    padding: var(--space-4) var(--space-5) !important;
    max-width: 100% !important;
}

body:has([data-testid="stSidebar"][aria-expanded="false"]) [data-testid="stMainBlockContainer"] {
    padding-top: 3rem !important;
}

[data-testid="stMarkdownContainer"] p {
    margin: 0;
}

[data-testid="stMarkdownContainer"]:has(> .wordmark),
[data-testid="stMarkdownContainer"]:has(> .section-label),
[data-testid="stMarkdownContainer"]:has(> .threshold-value),
[data-testid="stMarkdownContainer"]:has(> .device-caption),
[data-testid="stMarkdownContainer"]:has(> .model-card),
[data-testid="stMarkdownContainer"]:has(> .model-stack),
[data-testid="stMarkdownContainer"]:has(> .page-head),
[data-testid="stMarkdownContainer"]:has(> .upload-empty),
[data-testid="stMarkdownContainer"]:has(> .upload-selected),
[data-testid="stMarkdownContainer"]:has(> .notice),
[data-testid="stMarkdownContainer"]:has(> .media-frame),
[data-testid="stMarkdownContainer"]:has(> .compare-grid),
[data-testid="stMarkdownContainer"]:has(> .metric-card),
[data-testid="stMarkdownContainer"]:has(> .sr-only) {
    margin-bottom: 0 !important;
}

[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebarContent"] {
    background: var(--surface) !important;
}

@media (min-width: 1024px) {
    [data-testid="stSidebar"][aria-expanded="true"] {
        width: 18.75rem !important;
        min-width: 18.75rem !important;
        max-width: 18.75rem !important;
    }
}

[data-testid="stSidebarHeader"] {
    position: absolute !important;
    top: 0.3rem !important;
    right: -0.5rem !important;
    left: auto !important;
    width: auto !important;
    height: auto !important;
    min-height: 0 !important;
    padding: 0 !important;
    margin: 0 !important;
    background: transparent !important;
    z-index: 20 !important;
    justify-content: flex-end !important;
}

[data-testid="stSidebarHeader"] [data-testid="stSidebarCollapseButton"] {
    margin: 0 0 0 auto !important;
}

[data-testid="stSidebarHeader"] [data-testid="stLogoSpacer"] {
    display: none !important;
}

[data-testid="stSidebarUserContent"] {
    padding: 0.9rem 0 1.5rem !important;
}

[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] {
    gap: var(--space-4) !important;
}

.wordmark-sub {
    font-family: 'Space Mono', Consolas, monospace;
    font-size: 0.75rem;
    line-height: 1.55;
    color: var(--text-muted);
    margin: 0.5rem 0 0.7rem;
    max-width: 100%;
}

[data-testid="stSidebar"] [data-testid="stElementContainer"] {
    width: 100% !important;
}

.st-key-rail_model, .st-key-rail_threshold {
    gap: var(--space-2) !important;
}

.wordmark {
    padding-top: 0.2rem;
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    font-size: 1.375rem;
    font-weight: 700;
    line-height: 1.15;
    letter-spacing: 0.01em;
    text-transform: uppercase;
    color: var(--text-primary);
    margin: 0;
}

.section-label {
    font-family: 'Space Mono', Consolas, monospace;
    font-size: 0.8125rem;
    font-weight: 700;
    line-height: 1.4;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin: 0;
}

.threshold-value {
    font-family: 'Space Mono', Consolas, monospace;
    font-size: 0.8125rem;
    line-height: 1.4;
    color: var(--text-primary);
    margin: 0;
}

.device-caption {
    display: flex;
    flex-direction: column;
    gap: 0;
    font-family: 'Space Mono', Consolas, monospace;
    font-size: 0.8125rem;
    line-height: 1.6;
    color: var(--text-muted);
}

.device-caption strong {
    color: var(--text-primary);
    font-weight: 700;
}

[data-testid="stRadio"] [role="radiogroup"] {
    background: var(--surface-raised) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: var(--radius-md) !important;
    padding: var(--space-2) var(--space-3) !important;
    gap: var(--space-2) !important;
    min-height: 0 !important;
    width: 100% !important;
}

[data-testid="stRadio"] [role="radiogroup"]:has(input:disabled),
[data-testid="stRadio"] [role="radiogroup"][aria-disabled="true"] {
    opacity: 0.45;
    cursor: not-allowed;
}

[data-testid="stRadio"] [role="radiogroup"] label[data-baseweb="radio"] {
    margin: 0 !important;
    padding: 0.25rem 0 !important;
    gap: 0.5rem;
    align-items: center !important;
    border-radius: var(--radius-sm);
    width: 100% !important;
    background: transparent !important;
}

[data-testid="stRadio"] [role="radiogroup"] label[data-baseweb="radio"] > div:first-of-type {
    width: 1rem !important;
    height: 1rem !important;
    flex: 0 0 1rem;
    background: transparent !important;
    border: 2px solid var(--border-strong) !important;
}

[data-testid="stRadio"] [role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) > div:first-of-type {
    border-color: var(--accent) !important;
}

[data-testid="stRadio"] [role="radiogroup"] label[data-baseweb="radio"] > div:first-of-type > div {
    width: 0.5rem !important;
    height: 0.5rem !important;
    background: transparent !important;
}

[data-testid="stRadio"] [role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) > div:first-of-type > div {
    background: var(--accent) !important;
}

[data-testid="stRadio"] [role="radiogroup"] label[data-baseweb="radio"] > div:nth-of-type(2) {
    color: var(--text-primary) !important;
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif !important;
    font-size: 0.875rem !important;
}

[data-testid="stRadio"] [role="radiogroup"] label[data-baseweb="radio"]:has(input:focus-visible) > div:first-of-type {
    box-shadow: 0 0 0 2px var(--background), 0 0 0 4px var(--text-primary) !important;
}

[data-testid="stSlider"] {
    padding: 0 !important;
}

[data-testid="stSlider"] [role="slider"] {
    width: 0.875rem !important;
    height: 0.875rem !important;
    background: var(--accent) !important;
    border: none !important;
    box-shadow: 0 0 0 2px var(--background) !important;
}

[data-testid="stSlider"] [role="slider"]:focus-visible {
    box-shadow: 0 0 0 2px var(--background), 0 0 0 4px var(--text-primary) !important;
}

[data-testid="stSlider"] [data-baseweb="slider"] > div > div > div:last-child {
    background-color: var(--border-strong) !important;
}

[data-testid="stSlider"] [data-testid="stSliderThumbValue"],
[data-testid="stSlider"] [data-testid="stSliderTickBar"] {
    display: none !important;
}

.model-card {
    background: var(--surface-raised);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: var(--space-3) var(--space-4);
}

.model-card.active {
    border-color: var(--accent);
}

.model-name {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    font-size: 1rem;
    font-weight: 700;
    line-height: 1.3;
}

.model-meta, .model-status, .model-loading {
    font-family: 'Space Mono', Consolas, monospace;
    font-size: 0.8125rem;
    line-height: 1.6;
    color: var(--text-muted);
}

.model-loading {
    color: var(--warning);
}

.model-stack {
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
}

.compare-grid {
    width: 100%;
    height: 100%;
    min-height: 0;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: var(--space-3);
}

.compare-cell {
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
    min-width: 0;
    min-height: 0;
}

.compare-cell > .media-frame {
    flex: 1 1 0;
    width: 100%;
    height: auto;
    min-height: 0;
}

.compare-cell .photo-stage {
    position: relative;
    overflow: hidden;
}

.compare-cell .photo-inner {
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: max(100cqw, 100cqh);
    height: max(100cqw, 100cqh);
    max-width: none;
    max-height: none;
}

.compare-cell > .metric-card {
    flex: 0 0 auto;
    white-space: normal;
    flex-wrap: wrap;
    overflow-x: visible;
}

.st-key-workspace {
    display: flex !important;
    flex-direction: column;
    gap: var(--space-3) !important;
    min-height: 0;
}

.st-key-workspace > [data-testid="stElementContainer"]:empty,
.st-key-workspace > [data-testid="stElementContainer"]:has([data-testid="stMarkdownContainer"]:empty) {
    display: none !important;
}

.st-key-workspace > [data-testid="stElementContainer"]:has(> [data-testid="stMarkdownContainer"] > .sr-only) {
    position: absolute !important;
    width: 1px !important;
    height: 1px !important;
    overflow: hidden !important;
}

[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(style) {
    display: none !important;
}

.page-head {
    padding: 0;
}

.page-title {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif !important;
    font-size: 2rem !important;
    font-weight: 800 !important;
    line-height: 1.1 !important;
    letter-spacing: 0.01em !important;
    text-transform: uppercase;
    color: var(--text-primary) !important;
    margin: 0 0 var(--space-1) !important;
    padding: 0 !important;
}

.page-sub {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif !important;
    font-size: 1.125rem !important;
    line-height: 1.6;
        color: var(--text-muted) !important;
    margin: 0 !important;
    max-width: 110ch;
}

.notice {
    background: var(--surface-raised);
    border: 1px solid var(--border);
    border-left: 3px solid var(--warning);
    border-radius: var(--radius-md);
    padding: var(--space-3) var(--space-4);
}

.notice-title {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    font-size: 0.875rem;
    font-weight: 700;
    line-height: 1.6;
        color: var(--text-primary);
    margin: 0 0 0.25rem;
}

.notice-body {
    font-family: 'Space Mono', Consolas, monospace;
    font-size: 0.8125rem;
    line-height: 1.6;
    color: var(--text-muted);
    margin: 0;
}

.notice code {
    font-family: 'Space Mono', Consolas, monospace;
    color: var(--text-primary);
}

.st-key-upload_box {
    background: var(--surface-raised) !important;
    border: 1px dashed var(--border-strong) !important;
    border-radius: var(--radius-lg) !important;
    padding: var(--space-4) var(--space-5) !important;
}

.st-key-upload_box:has([data-testid="stFileUploaderDropzone"] > div > span) {
    border-color: var(--accent) !important;
}

.st-key-upload_box:has([data-testid="stFileChip"]) {
    padding: 0.5rem 1rem !important;
    gap: 0 !important;
}

.st-key-status_bar [data-testid="stHorizontalBlock"] {
    align-items: center !important;
    gap: var(--space-3) !important;
}

.st-key-status_bar .st-key-upload_box {
    border: none !important;
    background: transparent !important;
    padding: 0 !important;
    width: max-content !important;
    min-width: 9.5rem !important;
}

.st-key-status_bar .st-key-upload_box > [data-testid="stVerticalBlock"] {
    gap: 0 !important;
}

.media-frame.empty {
    border-style: dashed !important;
}

.frame-hint {
    display: flex;
    flex-direction: column;
    gap: 0.25rem;
    text-align: center;
    font-family: 'Space Mono', Consolas, monospace;
    font-size: 0.875rem;
    line-height: 1.6;
    color: var(--text-muted);
}

.frame-hint strong {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    font-size: 1rem;
    font-weight: 700;
    color: var(--text-primary);
}

.st-key-upload_box:has([data-testid="stFileChip"]) > [data-testid="stVerticalBlock"] {
    gap: 0 !important;
}

.st-key-upload_box > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(> [data-testid="stMarkdownContainer"]:empty) {
    display: none !important;
}

.st-key-upload_box [data-testid="stFileUploader"] {
    width: 100% !important;
}

.st-key-upload_box [data-testid="stFileUploaderDropzone"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    min-height: 0 !important;
    height: auto !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    gap: var(--space-2) !important;
    cursor: pointer;
}

.st-key-upload_box [data-testid="stFileUploaderDropzoneInstructions"] {
    display: none !important;
}

.st-key-upload_box [data-testid="stFileUploaderDropzone"] > div:has(> span) {
    background: transparent !important;
    box-shadow: none !important;
}

.st-key-upload_box [data-testid="stFileUploaderDropzone"] > div:has(> span) > span {
    font-size: 0 !important;
    color: var(--text-primary) !important;
}

.st-key-upload_box [data-testid="stFileUploaderDropzone"] > div:has(> span) > span::after {
    content: "Drop to select";
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    font-size: 0.875rem;
    font-weight: 700;
    color: var(--text-primary);
}

.upload-empty {
    text-align: center;
}

.upload-statement {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif !important;
    font-size: 1rem;
    font-weight: 700;
    line-height: 1.6;
    color: var(--text-primary);
    margin: 0 0 0.25rem;
}

.upload-hint {
    font-family: 'Space Mono', Consolas, monospace !important;
    font-size: 0.875rem !important;
    line-height: 1.6;
    color: var(--text-muted) !important;
    margin: 0;
}

.st-key-upload_box:has([data-testid="stFileChipIconError"]) .upload-hint::after {
    content: " This file type is not supported.";
    color: var(--warning);
    font-weight: 700;
}

.upload-selected {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: var(--space-3);
    flex-wrap: wrap;
    text-align: center;
}

.upload-line {
    font-family: 'Space Mono', Consolas, monospace !important;
    font-size: 0.875rem !important;
    line-height: 1.6;
    color: var(--text-muted) !important;
}

.upload-limit {
    flex-basis: 100%;
    font-family: 'Space Mono', Consolas, monospace;
    font-size: 0.8125rem;
    line-height: 1.6;
    color: var(--text-muted);
    margin: 0;
    text-align: center;
}

[data-testid="stFileChips"] {
    gap: var(--space-2) !important;
}

[data-testid="stFileChips"] > button {
    display: none !important;
}

[data-testid="stFileChip"] {
    display: inline-flex;
    align-items: center;
    gap: var(--space-2);
    min-height: 2rem;
    padding: 0.25rem 0.5rem;
    background: var(--surface) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: var(--radius-sm) !important;
    font-family: 'Space Mono', Consolas, monospace;
    font-size: 0.8125rem;
    line-height: 1.4;
    color: var(--text-primary);
}

[data-testid="stFileChipName"] {
    color: var(--text-primary) !important;
}

[data-testid="stFileChip"] > div:nth-of-type(2) {
    font-size: 0.8125rem !important;
    line-height: 1.4 !important;
}

[data-testid="stFileChipDeleteBtn"] button {
    color: var(--text-muted) !important;
}

[data-testid="stButton"] button,
.st-key-upload_box [data-testid="stFileUploaderDropzone"] button {
    border-radius: var(--radius-md) !important;
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif !important;
    font-size: 0.875rem !important;
    font-weight: 700 !important;
    min-height: 2.5rem !important;
    padding: 0.5rem 1rem !important;
    transition: box-shadow 150ms ease, background-color 150ms ease, border-color 150ms ease;
}

[data-testid="stButton"] button p,
.st-key-upload_box [data-testid="stFileUploaderDropzone"] button p {
    font-family: inherit !important;
    font-size: inherit !important;
    font-weight: inherit !important;
    color: inherit !important;
    margin: 0 !important;
}

[data-testid="stButton"] button span,
[data-testid="stButton"] button svg,
.st-key-upload_box [data-testid="stFileUploaderDropzone"] button span,
.st-key-upload_box [data-testid="stFileUploaderDropzone"] button svg {
    color: inherit !important;
}

[data-testid="stButton"] button > div,
[data-testid="stButton"] button > div *,
.st-key-upload_box [data-testid="stFileUploaderDropzone"] button > div,
.st-key-upload_box [data-testid="stFileUploaderDropzone"] button > div * {
    color: inherit !important;
}

button[data-testid="stBaseButton-secondary"] {
    background: transparent !important;
    border: 1px solid var(--border-strong) !important;
    color: var(--text-primary) !important;
}

button[data-testid="stBaseButton-primary"] {
    background: var(--accent) !important;
    border: 1px solid var(--accent) !important;
    color: var(--text-on-accent) !important;
}

button[data-testid="stBaseButton-primary"]:hover,
.st-key-upload_box button[data-testid="stBaseButton-secondary"]:hover {
    box-shadow: 0 0 0 3px var(--accent-glow) !important;
}

.st-key-upload_box button[data-testid="stBaseButton-secondary"] {
    background: var(--accent) !important;
    border: 1px solid var(--accent) !important;
    color: var(--text-on-accent) !important;
}

button:disabled,
button[disabled] {
    background: var(--surface-raised) !important;
    border: 1px solid var(--border-strong) !important;
    color: var(--text-muted) !important;
    opacity: 1 !important;
    box-shadow: none !important;
    cursor: not-allowed !important;
}

button[data-testid="stBaseButton-secondary"]:disabled {
    background: transparent !important;
    border-color: var(--border) !important;
}

.st-key-upload_box button[data-testid="stBaseButton-secondary"]:disabled {
    background: var(--surface-raised) !important;
    border-color: var(--border-strong) !important;
}

.st-key-run_controls [data-testid="stHorizontalBlock"] {
    gap: var(--space-2) !important;
}

button:focus-visible,
[data-testid="stFileUploaderDropzone"]:focus-visible,
[data-testid="stExpander"] summary:focus-visible,
[data-testid="stSidebarCollapseButton"]:focus-visible,
[data-testid="stSidebarCollapseButton"] button:focus-visible,
[data-testid="stExpandSidebarButton"]:focus-visible,
[data-testid="stExpandSidebarButton"] button:focus-visible {
    outline: none !important;
    box-shadow: 0 0 0 2px var(--background), 0 0 0 4px var(--text-primary) !important;
}

button, [role="slider"], [data-testid="stFileUploaderDropzone"], summary {
    scroll-margin-top: 3rem;
}

.st-key-frame_slot {
    flex: 1 1 0 !important;
    min-height: 0 !important;
    display: flex !important;
}

.st-key-workspace > *:has(> .st-key-frame_slot) {
    flex: 1 1 0 !important;
    min-height: 0 !important;
    display: flex !important;
}

.st-key-frame_slot > [data-testid="stElementContainer"] {
    width: 100% !important;
    height: 100% !important;
    flex: 1 1 auto !important;
    display: flex !important;
}

.st-key-frame_slot [data-testid="stMarkdown"],
.st-key-frame_slot [data-testid="stMarkdown"] > div,
.st-key-frame_slot [data-testid="stMarkdownContainer"] {
    width: 100% !important;
    height: 100% !important;
    flex: 1 1 auto !important;
}

.media-frame {
    width: 100%;
    height: 100%;
    min-height: 0;
    background: var(--background);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
}

.media-frame > img {
    display: block;
    max-width: 100%;
    max-height: 100%;
    width: auto;
    height: auto;
    object-fit: contain;
}

.photo-stage {
    width: 100%;
    height: 100%;
    container-type: size;
    display: flex;
    align-items: center;
    justify-content: center;
}

.photo-inner {
    position: relative;
    width: min(100cqw, calc(100cqh * var(--ar)));
    aspect-ratio: var(--ar);
    max-width: 100%;
    max-height: 100%;
}

.photo-inner > img {
    display: block;
    width: 100%;
    height: 100%;
    object-fit: contain;
}

.photo-overlay {
    position: absolute;
    inset: 0;
    pointer-events: none;
}

.det-box {
    position: absolute;
    box-sizing: border-box;
    border: 2px solid var(--model-color, var(--model-retinanet));
    box-shadow: 0 0 0 3px var(--background);
}

.det-label {
    position: absolute;
    box-sizing: border-box;
    transform: translateY(-100%);
    background: var(--model-color, var(--model-retinanet));
    color: var(--text-on-accent);
    border: 1px solid var(--background);
    border-radius: var(--radius-sm);
    padding: 0.25rem;
    font-family: 'Space Mono', Consolas, monospace;
    font-size: 0.8125rem;
    font-weight: 700;
    line-height: 1.4;
    white-space: nowrap;
}

.det-label.inside {
    transform: none;
}

.metric-card {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    min-height: 2.5rem;
    padding: 0.5rem 1rem;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    font-family: 'Space Mono', Consolas, monospace;
    font-size: 0.8125rem;
    line-height: 1.4;
    color: var(--text-muted);
    white-space: nowrap;
    overflow-x: auto;
    scrollbar-width: none;
}

.metric-card::-webkit-scrollbar {
    display: none;
}

.metric-seg {
    display: inline-flex;
    align-items: baseline;
    gap: 0.25rem;
}

.m-label {
    color: var(--text-muted);
}

.m-value {
    color: var(--accent);
    font-weight: 700;
}

.m-sep {
    color: var(--border-strong);
}

.metric-status {
    display: inline-flex;
    align-items: center;
    gap: var(--space-2);
    color: var(--text-muted);
}

.live-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: var(--radius-full);
    background: var(--accent-strong);
    box-shadow: 0 0 0 4px var(--accent-glow);
    flex: 0 0 auto;
}

.metric-card.running .live-dot {
    animation: live-pulse 1.5s ease-in-out infinite;
}

@keyframes live-pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.45; }
}

@media (prefers-reduced-motion: reduce) {
    .live-dot {
        animation: none !important;
    }
}

[data-testid="stExpander"] {
    border: none !important;
    background: transparent !important;
}

[data-testid="stExpander"] details {
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    background: var(--surface) !important;
}

[data-testid="stExpander"] summary {
    font-family: 'Space Mono', Consolas, monospace !important;
    font-size: 0.8125rem !important;
    color: var(--text-muted) !important;
}

[data-testid="stAlert"] {
    background: var(--surface-raised) !important;
    border: 1px solid var(--border) !important;
    border-left: 3px solid var(--warning) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-primary) !important;
}

[data-testid="stAlert"] p {
    font-family: 'Space Mono', Consolas, monospace !important;
    font-size: 0.8125rem !important;
}

.sr-only {
    position: absolute !important;
    width: 1px !important;
    height: 1px !important;
    padding: 0 !important;
    margin: -1px !important;
    overflow: hidden !important;
    clip: rect(0, 0, 0, 0) !important;
    white-space: nowrap !important;
    border: 0 !important;
}

::-webkit-scrollbar {
    width: 4px;
    height: 4px;
}

::-webkit-scrollbar-track {
    background: var(--background);
}

::-webkit-scrollbar-thumb {
    background: var(--border);
    border-radius: 2px;
}

@media (min-width: 1024px) and (min-height: 720px) {
    [data-testid="stMain"] {
        height: 100vh !important;
        overflow: auto !important;
    }

    [data-testid="stMainBlockContainer"] {
        height: 100vh !important;
    }

    .st-key-workspace {
        height: calc(100vh - 2rem) !important;
        flex: 1 1 auto !important;
    }

    body:has([data-testid="stSidebar"][aria-expanded="false"]) .st-key-workspace {
        height: calc(100vh - 4rem) !important;
    }
}

@media (max-width: 1023px), (max-height: 719px) {
    [data-testid="stSidebar"] {
        position: fixed !important;
        top: 0 !important;
        left: 0 !important;
        height: 100vh !important;
        z-index: 1000 !important;
    }

    [data-testid="stSidebarContent"] {
        height: 100vh !important;
    }

    [data-testid="stMain"] {
        height: 100vh !important;
        width: 100% !important;
        overflow: auto !important;
    }

    body:has([data-testid="stSidebar"][aria-expanded="false"]) [data-testid="stMainBlockContainer"] {
        padding-top: 3rem !important;
    }

    .st-key-workspace {
        height: auto !important;
    }

    .st-key-workspace > *:has(> .st-key-frame_slot) {
        flex: 0 0 auto !important;
        min-height: 0 !important;
        display: block !important;
    }

    .st-key-frame_slot {
        flex: 0 0 auto !important;
        min-height: 0 !important;
    }

    .media-frame {
        height: min(80vh, calc(100vh - 168px)) !important;
        min-height: 0 !important;
    }

    .media-frame > img {
        max-height: 100% !important;
    }

    .compare-grid {
        height: auto !important;
    }

    .compare-cell > .media-frame {
        flex: 0 0 auto;
        height: min(38vh, calc(50vh - 96px)) !important;
    }

    .metric-card {
        white-space: normal;
        flex-wrap: wrap;
        overflow-x: visible;
    }
}

@media (max-width: 767px) {
    .compare-grid {
        grid-template-columns: 1fr;
    }

    .compare-cell > .media-frame {
        height: min(40vh, calc(100vh - 260px)) !important;
    }
}

@media (min-width: 768px) and (max-width: 1023px), (min-width: 768px) and (max-height: 719px) {
    body:has([data-testid="stSidebar"][aria-expanded="true"]) [data-testid="stMainBlockContainer"] {
        padding-left: 20rem !important;
    }
}

@media (pointer: coarse) {
    [data-testid="stButton"] button,
    .st-key-upload_box [data-testid="stFileUploaderDropzone"] button {
        min-height: 2.75rem !important;
    }

    [data-testid="stFileChip"] {
        min-height: 2.75rem !important;
    }

    [data-testid="stRadio"] [role="radiogroup"] label[data-baseweb="radio"] {
        min-height: 2.75rem;
    }
}

.compare-grid {
    height: 100% !important;
}

.compare-cell > .media-frame {
    flex: 1 1 0;
    height: auto !important;
}

body:has(.compare-grid) [data-testid="stMainBlockContainer"] {
    height: 100vh !important;
}

body:has(.compare-grid) [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {
    height: 100% !important;
    min-height: 0 !important;
}

body:has(.compare-grid) [data-testid="stLayoutWrapper"]:has(> .st-key-workspace) {
    flex: 1 1 0% !important;
    min-height: 0 !important;
}

body:has(.compare-grid) .st-key-workspace {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    height: auto !important;
}

body:has(.compare-grid) .st-key-workspace > *:has(> .st-key-frame_slot) {
    flex: 1 1 0 !important;
    display: flex !important;
    min-height: 0 !important;
}

body:has(.compare-grid) .st-key-frame_slot {
    flex: 1 1 0 !important;
    min-height: 0 !important;
}

body:has(.compare-grid) .st-key-frame_slot > [data-testid="stElementContainer"],
body:has(.compare-grid) .st-key-frame_slot [data-testid="stMarkdown"],
body:has(.compare-grid) .st-key-frame_slot [data-testid="stMarkdown"] > div,
body:has(.compare-grid) .st-key-frame_slot [data-testid="stMarkdownContainer"] {
    height: 100% !important;
}
</style>
"""

@st.cache_resource(show_spinner=False)
def _build_model(model_name):
    """Build the architecture matching the checkpoint and load its weights."""
    cfg = MODEL_CONFIGS[model_name]
    num_classes = cfg["num_classes"]

    state = torch.load(checkpoint_path(cfg), map_location=DEVICE)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]

    info = _detect_arch(state)

    if info["arch"] == "fasterrcnn":
        if info["extra_fpn_layer"]:
            from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
            from torchvision.models.detection.faster_rcnn import FasterRCNN

            backbone = resnet_fpn_backbone(
                backbone_name="resnet50",
                weights=None,
                trainable_layers=5,
                returned_layers=[1, 2, 3, 4],
            )
            model = FasterRCNN(backbone, num_classes=num_classes)
        else:
            model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
                weights=None, weights_backbone=None, num_classes=num_classes
            )
    else:
        model = torchvision.models.detection.retinanet_resnet50_fpn(
            weights=None, weights_backbone=None, num_classes=num_classes
        )
        if info["has_bn"]:
            in_channels = model.backbone.out_channels
            num_anchors = model.head.classification_head.num_anchors
            model.head.classification_head = RetinaNetClassificationHead(
                in_channels,
                num_anchors,
                num_classes,
                norm_layer=partial(nn.BatchNorm2d),
            )

    model.load_state_dict(state, strict=True)
    model.to(DEVICE).eval()

    arch_label = "Faster R-CNN" if info["arch"] == "fasterrcnn" else "RetinaNet"
    return model, f"{arch_label}, ResNet-50 FPN"

def load_model(model_name):
    """Return the cached model and keep DETECTED_ARCH filled on cache hits."""
    model, arch_label = _build_model(model_name)
    DETECTED_ARCH[model_name] = arch_label
    return model

def _prepare_input(frame_bgr, imgsz=640):
    """Build the model input tensor once so both timings share one input."""
    h0, w0 = frame_bgr.shape[:2]
    scale = imgsz / max(h0, w0)
    nh, nw = int(h0 * scale), int(w0 * scale)
    resized = cv2.resize(frame_bgr, (nw, nh))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return F.to_tensor(rgb).to(DEVICE), scale

@torch.inference_mode()
def _forward_prepared(model, prepared):
    """Run one forward pass on a prepared tensor and scale boxes back."""
    tensor, scale = prepared
    out = model([tensor])[0]
    boxes = out["boxes"].detach().cpu().numpy() / scale
    scores = out["scores"].detach().cpu().numpy()
    labels = out["labels"].detach().cpu().numpy()
    return boxes, scores, labels

def infer(model, frame_bgr, imgsz=640):
    """Run one forward pass and return boxes scaled back to the original size."""
    return _forward_prepared(model, _prepare_input(frame_bgr, imgsz))

def _synchronize_device():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

def _time_models(models, frame_bgr, threshold):
    """Return per-model median timings and detections on the same input."""
    prepared = _prepare_input(frame_bgr)

    if DEVICE.type == "cuda" and len(models) > 1:
        torch.cuda.empty_cache()

    _synchronize_device()
    for _ in range(BENCHMARK_WARMUP_RUNS):
        for model in models.values():
            _forward_prepared(model, prepared)
    _synchronize_device()

    names = list(models)
    samples = {name: [] for name in names}
    last = {}
    for run_index in range(BENCHMARK_TIMED_RUNS):
        order = names if run_index % 2 == 0 else names[::-1]
        for name in order:
            _synchronize_device()
            start = time.perf_counter()
            boxes, scores, _ = _forward_prepared(models[name], prepared)
            _synchronize_device()
            samples[name].append(time.perf_counter() - start)
            last[name] = (boxes, scores)

    results = {}
    for name in names:
        boxes, scores = last[name]
        timings = samples[name]
        results[name] = {
            "dt": float(np.median(timings)),
            "dt_min": float(min(timings)),
            "dt_max": float(max(timings)),
            "runs": len(timings),
            "detections": _filter_detections(boxes, scores, threshold),
        }
    return results

def _run_compare(models, frame_bgr, threshold):
    """Run every model on the same frame under the same fair timing."""
    return _time_models(models, frame_bgr, threshold)

def _run_single(model, model_name, frame_bgr, threshold):
    """Single-model photo runs use the same benchmark as the comparison."""
    return _time_models({model_name: model}, frame_bgr, threshold)[model_name]

def _hex_to_bgr(value):
    value = value.lstrip("#")
    r, g, b = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return b, g, r

def _filter_detections(boxes, scores, threshold):
    return [
        (box, float(score))
        for box, score in zip(boxes, scores)
        if float(score) >= threshold
    ]

def draw(frame_bgr, detections, model_name):
    """Draw halo + model-colour stroke + opaque label plate on a video frame."""
    color = _hex_to_bgr(MODEL_CONFIGS[model_name]["color"])
    height, width = frame_bgr.shape[:2]
    font_scale = max(0.45, min(0.8, min(width, height) / 1200.0))
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1

    placed = []
    count = 0
    for box, score in sorted(detections, key=lambda item: item[1], reverse=True):
        count += 1
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width - 1, x2), min(height - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        cv2.rectangle(
            frame_bgr,
            (max(0, x1 - 3), max(0, y1 - 3)),
            (min(width - 1, x2 + 3), min(height - 1, y2 + 3)),
            TOKEN_BACKGROUND_BGR,
            3,
        )
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)

        text = f"smoke {score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
        pad = 4
        lx1, lx2 = x1, x1 + tw + 2 * pad
        ly2 = y1 - 2
        ly1 = ly2 - th - 2 * pad
        if ly1 < 0:
            ly1, ly2 = y1 + 2, y1 + 2 + th + 2 * pad
        if lx2 >= width:
            shift = lx2 - (width - 1)
            lx1, lx2 = max(0, lx1 - shift), width - 1
        if ly2 >= height:
            shift = ly2 - (height - 1)
            ly1, ly2 = max(0, ly1 - shift), height - 1

        rect = (lx1, ly1, lx2, ly2)
        overlaps = any(
            not (lx2 < px1 or lx1 > px2 or ly2 < py1 or ly1 > py2)
            for px1, py1, px2, py2 in placed
        )
        if len(placed) >= LABEL_LIMIT or overlaps:
            continue

        placed.append(rect)
        cv2.rectangle(
            frame_bgr,
            (max(0, lx1 - 1), max(0, ly1 - 1)),
            (min(width - 1, lx2 + 1), min(height - 1, ly2 + 1)),
            TOKEN_BACKGROUND_BGR,
            -1,
        )
        cv2.rectangle(frame_bgr, (lx1, ly1), (lx2, ly2), color, -1)
        cv2.putText(
            frame_bgr,
            text,
            (lx1 + pad, ly2 - pad),
            font,
            font_scale,
            TOKEN_TEXT_ON_ACCENT_BGR,
            thickness,
            cv2.LINE_AA,
        )

    return frame_bgr, count

def _upload_signature(uploaded):
    if uploaded is None:
        return None
    return (getattr(uploaded, "file_id", None), uploaded.name, uploaded.size)

def _encode_jpeg_b64(frame_bgr):
    try:
        ok, buf = cv2.imencode(
            ".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88]
        )
        if not ok:
            return None
        return base64.b64encode(buf.tobytes()).decode("ascii")
    except Exception:  # noqa: BLE001 - surfaced as a notice by the caller
        return None

def _overlaps(a, b, margin=0.0):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (
        ax2 + margin < bx1
        or ax1 - margin > bx2
        or ay2 + margin < by1
        or ay1 - margin > by2
    )

def photo_frame_html(frame_bgr, detections, model_name):
    """Render the photo with a DOM overlay of boxes and real text labels."""
    height, width = frame_bgr.shape[:2]
    encoded = _encode_jpeg_b64(frame_bgr)
    if encoded is None:
        return ""
    color = MODEL_CONFIGS[model_name]["color"]

    boxes_html = []
    labels_html = []
    placed = []
    for box, score in sorted(detections, key=lambda item: item[1], reverse=True):
        x1, y1, x2, y2 = [float(v) for v in box]
        x1 = max(0.0, min(width, x1))
        y1 = max(0.0, min(height, y1))
        x2 = max(0.0, min(width, x2))
        y2 = max(0.0, min(height, y2))
        if x2 <= x1 or y2 <= y1:
            continue

        left = x1 / width * 100.0
        top = y1 / height * 100.0
        box_w = (x2 - x1) / width * 100.0
        box_h = (y2 - y1) / height * 100.0
        boxes_html.append(
            '<div class="det-box" style="left:{:.3f}%;top:{:.3f}%;'
            'width:{:.3f}%;height:{:.3f}%"></div>'.format(
                left, top, box_w, box_h
            )
        )

        if len(placed) >= LABEL_LIMIT:
            continue

        text = f"smoke {score:.2f}"
        label_w = 0.018 + 0.0105 * len(text)
        label_h = 0.062
        label_left = min(left / 100.0, 1.0 - label_w)
        label_top = top / 100.0 - label_h
        inside = label_top < 0.0
        if inside:
            label_top = top / 100.0
        rect = (
            label_left,
            label_top,
            label_left + label_w,
            label_top + label_h,
        )
        if any(_overlaps(rect, other, margin=0.004) for other in placed):
            continue
        placed.append(rect)

        cls = "det-label inside" if inside else "det-label"
        labels_html.append(
            '<div class="{}" style="left:{:.3f}%;top:{:.3f}%">{}</div>'.format(
                cls, label_left * 100.0, label_top * 100.0, escape(text)
            )
        )

    count = len(boxes_html)
    alt = "Annotated photo, {} smoke detection{}".format(
        count, "" if count == 1 else "s"
    )
    return (
        '<div class="media-frame" style="--model-color:{color};'
        '--ar:{ar:.6f}">'
        '<div class="photo-stage">'
        '<div class="photo-inner" style="--ar:{ar:.6f}">'
        '<img src="data:image/jpeg;base64,{image}" alt="{alt}">'
        '<div class="photo-overlay">{boxes}{labels}</div>'
        "</div></div></div>"
    ).format(
        color=color,
        ar=width / height,
        image=encoded,
        alt=escape(alt),
        boxes="".join(boxes_html),
        labels="".join(labels_html),
    )

def comparison_stats(results):
    """Summarise a two-model comparison for the summary bar (pure helper)."""
    rows = [
        (
            name,
            float(results[name]["dt"]),
            len(results[name]["detections"]),
        )
        for name in MODEL_CONFIGS
        if name in results
    ]
    if len(rows) < 2:
        return None

    first, second = rows[0], rows[1]
    fastest, slowest = (
        (first, second) if first[1] <= second[1] else (second, first)
    )
    gap = max(slowest[1] - fastest[1], 0.0)
    return {
        "fastest": fastest[0],
        "gap_ms": gap * 1000.0,
        "gap_pct": (gap / slowest[1] * 100.0) if slowest[1] > 0 else 0.0,
        "counts": {name: count for name, _, count in rows},
        "times": {name: seconds for name, seconds, _ in rows},
        "runs": {
            name: int(results[name].get("runs", 1))
            for name, _, _ in rows
        },
    }

def _time_aria(result):
    """Accessible description of a median timing and its spread."""
    dt = float(result["dt"])
    return (
        "Median processing time {:.1f} milliseconds over {} runs "
        "({:.1f} to {:.1f})"
    ).format(
        dt * 1000.0,
        int(result.get("runs", 1)),
        float(result.get("dt_min", dt)) * 1000.0,
        float(result.get("dt_max", dt)) * 1000.0,
    )

def compare_metric_html(model_name, result, threshold):
    color = MODEL_CONFIGS[model_name]["color"]
    detections = result["detections"]
    dt = float(result["dt"])
    segments = [
        ("", model_name, "Model {}".format(model_name)),
        (
            "Median",
            "{:.0f} ms".format(dt * 1000.0),
            _time_aria(result),
        ),
        (
            "Detections",
            str(len(detections)),
            "Detections {}".format(len(detections)),
        ),
    ]
    if detections:
        best = max(score for _, score in detections)
        segments.append(
            ("Top", "{:.2f}".format(best), "Top score {:.2f}".format(best))
        )
    else:
        segments.append(
            (
                "",
                "No smoke above {:.2f}".format(float(threshold)),
                "No smoke above {:.2f}".format(float(threshold)),
            )
        )
    return metric_html(segments, accent=color)

def _compare_empty_metric_html(model_name):
    color = MODEL_CONFIGS[model_name]["color"]
    segments = [
        ("", model_name, "Model {}".format(model_name)),
        ("Time", "NaN", "Processing time not available"),
        ("Detections", "NaN", "Detections not available"),
    ]
    return metric_html(segments, accent=color)

def _compare_crop_window(frame_bgr, results, aspect=1.0):
    """Choose a crop with the target aspect while keeping detections in frame."""
    height, width = frame_bgr.shape[:2]
    crop_w, crop_h = width, height
    if width / height > aspect:
        crop_w = max(1, int(round(height * aspect)))
    elif width / height < aspect:
        crop_h = max(1, int(round(width / aspect)))

    x0 = (width - crop_w) // 2
    y0 = (height - crop_h) // 2
    boxes = [
        (box, score)
        for result in results.values()
        for box, score in result["detections"]
    ]

    if boxes and crop_w < width:
        left = min(float(box[0]) for box, _ in boxes)
        right = max(float(box[2]) for box, _ in boxes)
        if right - left <= crop_w:
            center = (left + right) / 2.0
        else:
            best_box = max(boxes, key=lambda item: item[1])[0]
            center = (float(best_box[0]) + float(best_box[2])) / 2.0
        x0 = int(round(min(max(center - crop_w / 2.0, 0.0), width - crop_w)))

    if boxes and crop_h < height:
        top = min(float(box[1]) for box, _ in boxes)
        bottom = max(float(box[3]) for box, _ in boxes)
        if bottom - top <= crop_h:
            center = (top + bottom) / 2.0
        else:
            best_box = max(boxes, key=lambda item: item[1])[0]
            center = (float(best_box[1]) + float(best_box[3])) / 2.0
        y0 = int(round(min(max(center - crop_h / 2.0, 0.0), height - crop_h)))

    return x0, y0, crop_w, crop_h

def _shift_detections(detections, x0, y0, crop_w, crop_h):
    """Move boxes into the crop and drop the parts outside it."""
    shifted = []
    for box, score in detections:
        x1 = max(0.0, float(box[0]) - x0)
        y1 = max(0.0, float(box[1]) - y0)
        x2 = min(float(crop_w), float(box[2]) - x0)
        y2 = min(float(crop_h), float(box[3]) - y0)
        if x2 > x1 and y2 > y1:
            shifted.append((np.array([x1, y1, x2, y2]), score))
    return shifted

def compare_frame_html(frame_bgr, results, threshold):
    """Two annotated snapshots side by side, each with its own metric."""
    x0, y0, crop_w, crop_h = _compare_crop_window(frame_bgr, results)
    cropped = frame_bgr[y0:y0 + crop_h, x0:x0 + crop_w]

    cells = []
    for model_name in MODEL_CONFIGS:
        result = results.get(model_name)
        if result is None:
            return ""
        visible = _shift_detections(
            result["detections"], x0, y0, crop_w, crop_h
        )
        frame_html = photo_frame_html(cropped, visible, model_name)
        if not frame_html:
            return ""
        cells.append(
            '<section class="compare-cell" style="--model-color:{color}" '
            'aria-label="{name} result">'
            "{frame}{metric}"
            "</section>".format(
                color=MODEL_CONFIGS[model_name]["color"],
                name=escape(model_name),
                frame=frame_html,
                metric=compare_metric_html(model_name, result, threshold),
            )
        )
    return '<div class="compare-grid">{}</div>'.format("".join(cells))

def compare_empty_html():
    """Empty comparison frame: both snapshots exist before a file is chosen."""
    cells = []
    for model_name in MODEL_CONFIGS:
        cells.append(
            '<section class="compare-cell" style="--model-color:{color}">'
            '<div class="media-frame empty">'
            '<div class="frame-hint">'
            "<strong>No snapshot yet</strong>"
            "<span>Upload an image to run {name}.</span>"
            "</div></div>"
            "{metric}"
            "</section>".format(
                color=MODEL_CONFIGS[model_name]["color"],
                name=escape(model_name),
                metric=_compare_empty_metric_html(model_name),
            )
        )
    return '<div class="compare-grid">{}</div>'.format("".join(cells))

def compare_summary_html(results):
    stats = comparison_stats(results)
    if stats is None:
        return compare_empty_summary_html()

    names = [name for name in MODEL_CONFIGS if name in stats["counts"]]
    first_count = stats["counts"][names[0]]
    second_count = stats["counts"][names[1]]
    diff = first_count - second_count
    det_value = (
        "{:+d} ({} / {})".format(diff, first_count, second_count)
        if diff
        else "0 ({} / {})".format(first_count, second_count)
    )
    faster = "Tie" if stats["gap_ms"] < 1.0 else stats["fastest"]
    times = ", ".join(
        "{} {:.0f} ms".format(name, stats["times"][name] * 1000.0)
        for name in names
    )
    runs = stats["runs"][names[0]]
    segments = [
        (
            "Faster",
            faster,
            "Faster model: {}. Median times over {} runs: {}.".format(
                faster, runs, times
            ),
        ),
        (
            "Gap",
            "{:.0f} ms ({:.0f}%)".format(stats["gap_ms"], stats["gap_pct"]),
            "Median time gap {:.0f} milliseconds, {:.0f} percent of the slower run".format(
                stats["gap_ms"], stats["gap_pct"]
            ),
        ),
        (
            "Δ Det",
            det_value,
            "Detections {} {}, {} {}".format(
                names[0], first_count, names[1], second_count
            ),
        ),
    ]
    return metric_html(segments)

def compare_empty_summary_html():
    segments = [
        ("Faster", "NaN", "Faster model not available"),
        ("Gap", "NaN", "Time gap not available"),
        ("Δ Det", "NaN", "Detection difference not available"),
    ]
    return metric_html(segments)

def video_frame_html(b64_image, det_count):
    if not b64_image:
        return ""
    alt = "Annotated video frame, {} smoke detection{}".format(
        det_count, "" if det_count == 1 else "s"
    )
    return (
        '<div class="media-frame">'
        '<img src="data:image/jpeg;base64,{}" alt="{}">'
        "</div>"
    ).format(b64_image, escape(alt))

def metric_html(segments, status_word=None, status_class="stopped", accent=None):
    parts = []
    for label, value, aria in segments:
        label_html = (
            '<span class="m-label">{}:</span>'.format(escape(label))
            if label
            else ""
        )
        parts.append(
            '<span class="metric-seg" role="group" aria-label="{}">'
            '{}<span class="m-value">{}</span></span>'.format(
                escape(aria), label_html, escape(value)
            )
        )
    body = '<span class="m-sep">|</span>'.join(parts)

    status_html = ""
    if status_word:
        status_html = (
            '<span class="metric-status">'
            '<span class="live-dot" aria-hidden="true"></span>'
            "<span>{}</span></span>"
            '<span class="m-sep">|</span>'
        ).format(escape(status_word))

    accent_attr = ' style="--accent:{}"'.format(escape(accent)) if accent else ""
    return '<div class="metric-card {}"{}>{} {}</div>'.format(
        status_class, accent_attr, status_html, body
    )

def notice_html(title, body):
    return (
        '<div class="notice" role="alert">'
        '<p class="notice-title">{}</p>'
        '<p class="notice-body">{}</p>'
        "</div>"
    ).format(escape(title), body)

def model_card_html(model_name, status, status_color, architecture, loading=False):
    color = MODEL_CONFIGS[model_name]["color"]
    loading_html = (
        '<div class="model-loading">Loading weights...</div>' if loading else ""
    )
    status_html = (
        '<div class="model-status" role="status" style="color:{color}">{status}</div>'
        .format(color=status_color, status=escape(status))
        if status
        else ""
    )
    return (
        '<div class="model-card active">'
        '<div class="model-name" style="color:{color}">{name}</div>'
        '<div class="model-meta">{arch}</div>'
        "{status}"
        "{loading}"
        "</div>"
    ).format(
        color=color,
        name=escape(model_name),
        arch=escape(architecture),
        status=status_html,
        loading=loading_html,
    )

def compare_cards_html():
    """Rail cards for both checkpoints while the compare option is selected."""
    cards = []
    for name, cfg in MODEL_CONFIGS.items():
        status, status_color = checkpoint_status(cfg)
        cards.append(
            model_card_html(
                name,
                status,
                status_color,
                DETECTED_ARCH.get(name, cfg["description"]),
                loading=os.path.exists(checkpoint_path(cfg))
                and name not in DETECTED_ARCH,
            )
        )
    return '<div class="model-stack">{}</div>'.format("".join(cards))

def uploader_label(uploaded):
    """Accessible name for the uploader: accepted formats, or replace control."""
    if uploaded is None:
        return SOURCE_LABEL
    return "Replace file, {}".format(uploaded.name)

def _render_source_bar(uploaded, disabled):
    """One uploader for photos and videos, with the metric slot beside it."""
    with st.container(key="status_bar"):
        upload_col, metric_col = st.columns(
            [0.28, 0.72], vertical_alignment="center"
        )
        with upload_col:
            with st.container(key="upload_box"):
                st.file_uploader(
                    uploader_label(uploaded),
                    type=SOURCE_TYPES,
                    key="source_file",
                    label_visibility="collapsed",
                    disabled=disabled,
                )
        with metric_col:
            metric_slot = st.empty()
            detail_slot = st.empty()
    return metric_slot, detail_slot

def _init_state():
    defaults = {
        "model_name": "RetinaNet",
        "threshold": 0.50,
        "active_model": None,
        "active_kind": None,
        "load_errors": {},
        "load_error_keys": {},
        "announce": "",
        "photo_file_sig": None,
        "photo_file_name": None,
        "photo_frame": None,
        "photo_decode_error": None,
        "photo_run": None,
        "photo_run_sig": None,
        "photo_error": None,
        "photo_error_sig": None,
        "compare_run": None,
        "compare_run_sig": None,
        "compare_error": None,
        "compare_error_sig": None,
        "video_file_sig": None,
        "video_file_name": None,
        "video_tmp_path": None,
        "video_total_frames": 0,
        "video_source_fps": 0.0,
        "video_playing": False,
        "video_stop_requested": False,
        "video_started": False,
        "video_ended": False,
        "video_next_index": 0,
        "video_frame_index": 0,
        "video_frame_bgr": None,
        "video_frame_b64": None,
        "video_fps": 0.0,
        "video_det_count": 0,
        "video_detections": [],
        "video_threshold": 0.50,
        "video_error": None,
        "video_last_announce": 0.0,
        "video_start_announced": False,
        "video_final_pending": False,
        "video_stop_pending": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

def _reset_photo_result():
    st.session_state["photo_file_sig"] = None
    st.session_state["photo_file_name"] = None
    st.session_state["photo_frame"] = None
    st.session_state["photo_decode_error"] = None
    st.session_state["photo_run"] = None
    st.session_state["photo_run_sig"] = None
    st.session_state["photo_error"] = None
    st.session_state["photo_error_sig"] = None
    st.session_state["compare_run"] = None
    st.session_state["compare_run_sig"] = None
    st.session_state["compare_error"] = None
    st.session_state["compare_error_sig"] = None

def _delete_video_temp():
    path = st.session_state.get("video_tmp_path")
    if path:
        try:
            os.unlink(path)
        except OSError:
            pass
    st.session_state["video_tmp_path"] = None

def _reset_video(delete_file=False):
    st.session_state["video_playing"] = False
    st.session_state["video_stop_requested"] = False
    st.session_state["video_started"] = False
    st.session_state["video_ended"] = False
    st.session_state["video_next_index"] = 0
    st.session_state["video_frame_index"] = 0
    st.session_state["video_frame_bgr"] = None
    st.session_state["video_frame_b64"] = None
    st.session_state["video_fps"] = 0.0
    st.session_state["video_det_count"] = 0
    st.session_state["video_detections"] = []
    st.session_state["video_threshold"] = 0.50
    st.session_state["video_error"] = None
    st.session_state["video_last_announce"] = 0.0
    st.session_state["video_start_announced"] = False
    st.session_state["video_final_pending"] = False
    st.session_state["video_stop_pending"] = False
    if delete_file:
        _delete_video_temp()
        st.session_state["video_file_sig"] = None
        st.session_state["video_file_name"] = None
        st.session_state["video_total_frames"] = 0
        st.session_state["video_source_fps"] = 0.0

def _sync_selection(model_name, kind):
    """Stop mid-run work when the detector or uploaded file kind changes."""
    changed = False
    if st.session_state["active_model"] is None:
        st.session_state["active_model"] = model_name
    if st.session_state["active_kind"] is None:
        st.session_state["active_kind"] = kind

    if st.session_state["active_kind"] != kind:
        _reset_video(delete_file=True)
        _reset_photo_result()
        st.session_state["active_kind"] = kind
        st.session_state["announce"] = ""
        changed = True

    if st.session_state["active_model"] != model_name:
        _reset_video(delete_file=False)
        _reset_photo_result()
        st.session_state["active_model"] = model_name
        st.session_state["announce"] = ""
        changed = True

    return changed

def _load_model_cached(model_name):
    cfg = MODEL_CONFIGS[model_name]
    path = checkpoint_path(cfg)
    try:
        key = (path, os.path.getmtime(path), os.path.getsize(path))
    except OSError as exc:
        return None, f"{type(exc).__name__}: {exc}"

    errors = st.session_state.setdefault("load_errors", {})
    error_keys = st.session_state.setdefault("load_error_keys", {})
    if errors.get(model_name) and error_keys.get(model_name) == key:
        return None, errors[model_name]

    try:
        model = load_model(model_name)
    except Exception as exc:  # noqa: BLE001 - the notice owns the message
        message = f"{type(exc).__name__}: {exc}"
        errors[model_name] = message
        error_keys[model_name] = key
        return None, message

    errors.pop(model_name, None)
    error_keys.pop(model_name, None)
    return model, None

def _photo_needs_run(uploaded, model_name, threshold):
    if uploaded is None:
        return False
    signature = _upload_signature(uploaded)
    state = st.session_state
    if state["photo_file_sig"] != signature:
        return True
    if state["photo_decode_error"]:
        return False
    run_sig = (signature, model_name, round(float(threshold), 2))
    if state["photo_run_sig"] == run_sig:
        return False
    if state["photo_error_sig"] == run_sig:
        return False
    return True

def _compare_run_signature(uploaded, threshold):
    return (
        _upload_signature(uploaded),
        round(float(threshold), 2),
        tuple(MODEL_CONFIGS.keys()),
    )

def _compare_needs_run(uploaded, threshold):
    if uploaded is None:
        return False
    signature = _upload_signature(uploaded)
    state = st.session_state
    if state["photo_file_sig"] != signature:
        return True
    if state["photo_decode_error"]:
        return False
    run_sig = _compare_run_signature(uploaded, threshold)
    if state["compare_run_sig"] == run_sig:
        return False
    if state["compare_error_sig"] == run_sig:
        return False
    return True

def _prepare_photo(uploaded):
    """Decode the selected image once per file, store the result in state."""
    state = st.session_state
    if uploaded is None:
        _reset_photo_result()
        state["announce"] = ""
        return
    signature = _upload_signature(uploaded)
    if state["photo_file_sig"] == signature:
        return

    _reset_photo_result()
    state["photo_file_sig"] = signature
    state["photo_file_name"] = uploaded.name
    state["announce"] = ""

    frame = cv2.imdecode(
        np.frombuffer(uploaded.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    if frame is None:
        state["photo_decode_error"] = uploaded.name
        state["announce"] = ""
    else:
        state["photo_frame"] = frame

def _prepare_video(uploaded):
    """Write the selected video to a temp path once per file."""
    state = st.session_state
    if uploaded is None:
        _reset_video(delete_file=True)
        state["announce"] = ""
        return

    signature = _upload_signature(uploaded)
    if signature == state["video_file_sig"]:
        return

    _reset_video(delete_file=True)
    state["announce"] = ""
    data = uploaded.getvalue()
    suffix = os.path.splitext(uploaded.name)[1].lower() or ".mp4"
    path = None
    try:
        fd, path = tempfile.mkstemp(prefix="wildfire_smoke_", suffix=suffix)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
    except OSError:
        if path:
            try:
                os.unlink(path)
            except OSError:
                pass
        state["video_file_sig"] = signature
        state["video_file_name"] = uploaded.name
        state["video_error"] = uploaded.name
        state["announce"] = ""
        return

    state["video_file_sig"] = signature
    state["video_file_name"] = uploaded.name
    state["video_tmp_path"] = path

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        state["video_error"] = uploaded.name
        state["announce"] = ""
    else:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        state["video_total_frames"] = max(total, 0)
        state["video_source_fps"] = max(fps, 0.0)
    cap.release()

def _source_failure_notice(name):
    filename = escape(name or "The selected file")
    return notice_html(
        "Could not open the video source.",
        "{} could not be opened. Re-encode it as an H.264 MP4, or try a shorter "
        "clip.".format(filename),
    )

def _frame_announcement(frame_index, total_frames, det_count):
    total = int(total_frames or 0)
    where = (
        "Frame {} of {}".format(frame_index, total)
        if total > 0
        else "Frame {}".format(frame_index)
    )
    if det_count == 0:
        return "{}, no detections".format(where)
    return "{}, {} detection{}".format(
        where, det_count, "" if det_count == 1 else "s"
    )

def _final_announcement(prefix="Finished."):
    state = st.session_state
    total = int(state["video_total_frames"] or 0)
    index = int(state["video_frame_index"] or 0)
    where = (
        "Frame {} of {}".format(index, total)
        if total > 0
        else "Frame {}".format(index)
    )
    count = int(state["video_det_count"] or 0)
    return "{} {}, {} detection{}.".format(
        prefix, where, count, "" if count == 1 else "s"
    )

def _start_video():
    state = st.session_state
    if not state["video_tmp_path"]:
        return
    if not state["video_playing"]:
        if state["video_ended"] or not state["video_started"]:
            state["video_next_index"] = 0
            state["video_frame_index"] = 0
            state["video_frame_bgr"] = None
            state["video_frame_b64"] = None
            state["video_fps"] = 0.0
            state["video_det_count"] = 0
            state["video_detections"] = []
            state["video_started"] = False
            state["video_ended"] = False
        state["video_error"] = None
        state["video_stop_requested"] = False
        state["video_playing"] = True
        state["video_last_announce"] = time.time()
        state["video_start_announced"] = False
        state["video_final_pending"] = False
        state["video_stop_pending"] = False
        state["announce"] = "Video started."

def _request_stop():
    if st.session_state["video_playing"]:
        st.session_state["video_stop_requested"] = True
        st.session_state["announce"] = "Stop requested."

def _stop_video_with_error():
    state = st.session_state
    state["video_playing"] = False
    state["video_stop_requested"] = False
    state["video_error"] = state["video_file_name"]
    state["announce"] = ""

def _run_video_chunk(model, model_name, threshold):
    state = st.session_state
    state["video_threshold"] = float(threshold)
    starting_chunk = not bool(state.get("video_start_announced"))
    path = state["video_tmp_path"]
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        _stop_video_with_error()
        return

    start = int(state["video_next_index"] or 0)
    try:
        if start > 0 and not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
            _stop_video_with_error()
            return

        total = int(state["video_total_frames"] or 0)
        processed = 0
        reached_end = False
        deadline = time.time() + CHUNK_SECONDS

        while processed < CHUNK_FRAMES and time.time() < deadline:
            ok, frame = cap.read()
            if not ok:
                reached_end = True
                break

            index = start + processed + 1
            try:
                t0 = time.time()
                boxes, scores, _ = infer(model, frame)
                dt = time.time() - t0
                detections = _filter_detections(boxes, scores, threshold)
                drawn, _ = draw(frame, detections, model_name)
                encoded = _encode_jpeg_b64(drawn)
            except Exception:  # noqa: BLE001 - surfaced as a source notice
                _stop_video_with_error()
                return

            if encoded is None:
                _stop_video_with_error()
                return

            state["video_frame_bgr"] = drawn
            state["video_frame_b64"] = encoded
            state["video_frame_index"] = index
            state["video_next_index"] = index
            state["video_det_count"] = len(detections)
            state["video_detections"] = [score for _, score in detections]
            state["video_started"] = True
            instantaneous = 1.0 / max(dt, 1e-6)
            previous = float(state["video_fps"] or 0.0)
            state["video_fps"] = (
                instantaneous
                if previous <= 0.0
                else previous * 0.7 + instantaneous * 0.3
            )
            processed += 1

            now = time.time()
            if not starting_chunk and now - float(state["video_last_announce"] or 0.0) >= 2.0:
                state["video_last_announce"] = now
                state["announce"] = _frame_announcement(
                    index, total, len(detections)
                )
    except Exception:  # noqa: BLE001 - decoding/read failures stop the run
        _stop_video_with_error()
        return
    finally:
        cap.release()

    if starting_chunk:
        state["video_start_announced"] = True

    if processed == 0 and not reached_end and start == 0:
        _stop_video_with_error()
        return

    finished = reached_end or (total > 0 and int(state["video_next_index"]) >= total)
    if finished:
        state["video_playing"] = False
        state["video_ended"] = True
        if starting_chunk:
            state["video_final_pending"] = True
        else:
            state["announce"] = _final_announcement()

def _metric_segments_for_video():
    state = st.session_state
    det_count = int(state["video_det_count"] or 0)
    scores = state["video_detections"] or []
    if scores:
        detection_value = "{} ({})".format(
            det_count, ", ".join("smoke {:.2f}".format(float(s)) for s in scores[:4])
        )
        if len(scores) > 4:
            detection_value += " +{} more".format(len(scores) - 4)
        detection_aria = "Detections {}, {}".format(
            det_count, ", ".join("smoke {:.2f}".format(float(s)) for s in scores)
        )
    else:
        detection_value = "0"
        detection_aria = "Detections 0"

    total = int(state["video_total_frames"] or 0)
    index = int(state["video_frame_index"] or 0)
    frame_value = (
        "{} of {}".format(index, total) if total > 0 else str(index)
    )

    segments = [
        ("FPS", "{:.1f}".format(float(state["video_fps"] or 0.0)), "Frames per second {:.1f}".format(float(state["video_fps"] or 0.0))),
        ("Detections", detection_value, detection_aria),
    ]
    if det_count == 0:
        threshold = float(state.get("video_threshold", 0.5))
        segments.append(
            (
                "",
                "No smoke above {:.2f}".format(threshold),
                "No smoke above {:.2f}".format(threshold),
            )
        )
    segments.extend(
        [
            ("Frame", frame_value, "Frame {}".format(frame_value)),
            ("Device", str(DEVICE), "Device {}".format(DEVICE)),
        ]
    )
    return segments, det_count, scores

def _render_status_node():
    announce = st.session_state.get("announce") or ""
    st.markdown(
        '<div class="sr-only" role="status" aria-live="polite">{}</div>'.format(
            escape(announce)
        ),
        unsafe_allow_html=True,
    )

def photo_empty_html():
    """Empty media frame: the media area exists before a file is chosen."""
    return (
        '<div class="media-frame empty">'
        '<div class="frame-hint">'
        "<strong>No file selected</strong>"
        "<span>Upload an image or a video to run the detector.</span>"
        "</div></div>"
    )

def empty_metric_html():
    """Status bar values before any photo has been processed."""
    segments = [
        ("Time", "NaN", "Processing time not available"),
        ("Detections", "NaN", "Detections not available"),
        ("Device", str(DEVICE), "Device {}".format(DEVICE)),
    ]
    return metric_html(segments, status_word=None)

def _render_intro():
    st.markdown(
        '<header class="page-head">'
        '<h1 class="page-title">Wildfire Smoke Detection</h1>'
        "</header>",
        unsafe_allow_html=True,
    )

def _render_photo_metric(
    model, frame_slot, metric_slot, detail_slot, model_name, threshold
):
    state = st.session_state
    uploaded = state.get("source_file")

    if uploaded is None:
        return

    if state["photo_decode_error"]:
        metric_slot.empty()
        return

    frame = state["photo_frame"]
    if frame is None:
        return

    needs_run = _photo_needs_run(uploaded, model_name, threshold)
    run_sig = (
        _upload_signature(uploaded),
        model_name,
        round(float(threshold), 2),
    )

    def fail_render():
        state["photo_error"] = "Could not encode the annotated image."
        state["photo_error_sig"] = run_sig
        state["photo_run"] = None
        state["photo_run_sig"] = None
        state["announce"] = ""
        st.rerun()

    if needs_run:
        previous = state["photo_run"]
        if previous is not None:
            previous_html = photo_frame_html(
                frame, previous["detections"], model_name
            )
            if not previous_html:
                fail_render()
            frame_slot.markdown(previous_html, unsafe_allow_html=True)
        metric_slot.markdown(
            '<div class="metric-card running">'
            '<span class="m-value">Running...</span></div>',
            unsafe_allow_html=True,
        )
        try:
            result = _run_single(model, model_name, frame, threshold)
        except Exception as exc:  # noqa: BLE001 - surfaced as a notice
            state["photo_error"] = f"{type(exc).__name__}: {exc}"
            state["photo_error_sig"] = run_sig
            state["photo_run"] = None
            state["photo_run_sig"] = None
            state["announce"] = ""
        else:
            dt = result["dt"]
            detections = result["detections"]
            state["photo_run"] = result
            state["photo_run_sig"] = run_sig
            state["photo_error"] = None
            state["photo_error_sig"] = None
            state["announce"] = (
                "Photo processed. {} smoke detection{}, {:.0f} milliseconds "
                "(median of {} runs)."
            ).format(
                len(detections),
                "" if len(detections) == 1 else "s",
                dt * 1000.0,
                result["runs"],
            )

        st.rerun()

    result = state["photo_run"]
    if result is None:
        if state["photo_error"]:
            metric_slot.empty()
        return

    detections = result["detections"]
    dt = result["dt"]
    result_html = photo_frame_html(frame, detections, model_name)
    if not result_html:
        fail_render()
    frame_slot.markdown(result_html, unsafe_allow_html=True)

    det_count = len(detections)
    if det_count:
        inline = detections[:4]
        detection_value = "{} ({})".format(
            det_count,
            ", ".join("smoke {:.2f}".format(score) for _, score in inline),
        )
        if det_count > 4:
            detection_value += " +{} more".format(det_count - 4)
        detection_aria = "Detections {}, {}".format(
            det_count,
            ", ".join("smoke {:.2f}".format(score) for _, score in detections),
        )
    else:
        detection_value = "0"
        detection_aria = "Detections 0"

    segments = [
        (
            "Median",
            "{:.0f} ms".format(dt * 1000.0),
            _time_aria(result),
        ),
        ("Detections", detection_value, detection_aria),
    ]
    if det_count == 0:
        segments.append(
            (
                "",
                "No smoke above {:.2f}".format(float(threshold)),
                "No smoke above {:.2f}".format(float(threshold)),
            )
        )
    segments.append(("Device", str(DEVICE), "Device {}".format(DEVICE)))

    metric_slot.markdown(
        metric_html(segments, status_word=None), unsafe_allow_html=True
    )

    with detail_slot.container():
        if det_count > 4:
            with st.expander("Detection scores"):
                st.markdown(
                    ", ".join(
                        "smoke {:.2f}".format(score) for _, score in detections
                    )
                )

def _comparison_method_expander():
    """Explain how the timings behind Faster and Gap are produced."""
    warmup_text = "{} pass{}".format(
        BENCHMARK_WARMUP_RUNS,
        "" if BENCHMARK_WARMUP_RUNS == 1 else "es",
    )
    rounds_text = "{} round{}".format(
        BENCHMARK_TIMED_RUNS,
        "" if BENCHMARK_TIMED_RUNS == 1 else "s",
    )
    with st.expander("How the comparison is measured"):
        st.markdown(
            "1. Both checkpoints stay loaded. The photo is decoded once "
            "and resized once to 640 px on the long side, then converted "
            "to a tensor. Both models receive that same tensor, so "
            "decoding and resizing are not part of the measured "
            "difference.\n"
            "2. Each model is warmed up on the tensor first ({}); warm-up "
            "time is not reported.\n"
            "3. The timed phase is {}. The order flips every round, "
            "RetinaNet then Baseline and then Baseline then RetinaNet, so "
            "neither model always runs first.\n"
            "4. Every timed run is bracketed by a device synchronisation. "
            "The clock covers the forward pass, NMS/post-processing and "
            "copying the results back to CPU: the work the app does for a "
            "photo.\n"
            "5. The displayed time is the per-model median; the caption "
            "above also shows the min-max spread. Faster and Gap use "
            "these medians, and a gap below 1 ms is shown as a tie.\n"
            "6. The confidence threshold is applied to the outputs "
            "afterwards, identically for both models. Each model keeps "
            "its own NMS and post-processing settings, so this compares "
            "the models as they ship, not identical amounts of work.\n"
            "7. A single-model photo run follows the same procedure. In "
            "Compare both, both models stay resident on the GPU together, "
            "so both numbers come from the same conditions.".format(
                warmup_text, rounds_text
            )
        )

def _render_compare_photo(
    models, frame_slot, metric_slot, detail_slot, threshold
):
    state = st.session_state
    uploaded = state.get("source_file")

    if uploaded is None:
        return

    if state["photo_decode_error"]:
        metric_slot.empty()
        return

    frame = state["photo_frame"]
    if frame is None:
        return

    needs_run = _compare_needs_run(uploaded, threshold)
    run_sig = _compare_run_signature(uploaded, threshold)

    def fail_render():
        state["compare_error"] = "Could not encode the annotated image."
        state["compare_error_sig"] = run_sig
        state["compare_run"] = None
        state["compare_run_sig"] = None
        state["announce"] = ""
        st.rerun()

    if needs_run:
        previous = state["compare_run"]
        if previous is not None:
            previous_html = compare_frame_html(
                frame, previous, threshold
            )
            if not previous_html:
                fail_render()
            frame_slot.markdown(previous_html, unsafe_allow_html=True)
        metric_slot.markdown(
            metric_html(
                [
                    (
                        "Status",
                        "Running both models",
                        "Running both models",
                    )
                ],
                status_word="Running",
                status_class="running",
            ),
            unsafe_allow_html=True,
        )
        try:
            results = _run_compare(models, frame, threshold)
        except Exception as exc:  # noqa: BLE001 - surfaced as a notice
            state["compare_error"] = f"{type(exc).__name__}: {exc}"
            state["compare_error_sig"] = run_sig
            state["compare_run"] = None
            state["compare_run_sig"] = None
            state["announce"] = ""
        else:
            state["compare_run"] = results
            state["compare_run_sig"] = run_sig
            state["compare_error"] = None
            state["compare_error_sig"] = None
            state["announce"] = "Comparison finished. {}.".format(
                ", ".join(
                    "{} {:.0f} milliseconds median".format(
                        name, float(result["dt"]) * 1000.0
                    )
                    for name, result in results.items()
                )
            )

        st.rerun()

    results = state["compare_run"]
    if results is None:
        if state["compare_error"]:
            metric_slot.empty()
        return

    result_html = compare_frame_html(frame, results, threshold)
    if not result_html:
        fail_render()
    frame_slot.markdown(result_html, unsafe_allow_html=True)
    metric_slot.markdown(compare_summary_html(results), unsafe_allow_html=True)

    with detail_slot.container():
        spread = "; ".join(
            "{} {:.0f} ms (range {:.0f}-{:.0f})".format(
                name,
                float(result["dt"]) * 1000.0,
                float(result["dt_min"]) * 1000.0,
                float(result["dt_max"]) * 1000.0,
            )
            for name, result in results.items()
        )
        st.caption(
            "{} Median of {} synchronized runs per model after {} warm-up "
            "passes, timed in alternating order on the same 640 px input. "
            "Each model keeps its own post-processing settings.".format(
                spread + ".", BENCHMARK_TIMED_RUNS, BENCHMARK_WARMUP_RUNS
            )
        )
        _comparison_method_expander()
        if any(
            len(result["detections"]) > 4 for result in results.values()
        ):
            with st.expander("Detection scores"):
                for model_name, result in results.items():
                    detections = result["detections"]
                    if detections:
                        scores = ", ".join(
                            "smoke {:.2f}".format(score)
                            for _, score in detections
                        )
                        st.markdown("**{}**: {}".format(model_name, scores))
                    else:
                        st.markdown("**{}**: no detections".format(model_name))

def _render_compare_workspace(
    models, threshold, notice_slot, metric_slot, detail_slot
):
    state = st.session_state

    if state["photo_decode_error"]:
        notice_slot.markdown(
            notice_html(
                "Could not decode this image.",
                "<code>{}</code> could not be decoded. Try a PNG or a "
                "re-saved JPG.".format(
                    escape(state["photo_file_name"] or "")
                ),
            ),
            unsafe_allow_html=True,
        )

    if state["compare_error"]:
        notice_slot.markdown(
            notice_html(
                "The comparison could not be completed.",
                "One of the detectors raised an error. Details: "
                "<code>{}</code>.".format(escape(state["compare_error"])),
            ),
            unsafe_allow_html=True,
        )
        if st.button("Retry", key="retry_compare", type="secondary"):
            state["compare_error"] = None
            state["compare_error_sig"] = None
            st.rerun()

    with st.container(key="frame_slot"):
        frame_slot = st.empty()

    if state["photo_frame"] is not None:
        _render_compare_photo(
            models, frame_slot, metric_slot, detail_slot, threshold
        )
    else:
        frame_slot.markdown(compare_empty_html(), unsafe_allow_html=True)
        metric_slot.markdown(
            compare_empty_summary_html(), unsafe_allow_html=True
        )
        with detail_slot.container():
            _comparison_method_expander()
    _render_status_node()

def _render_video_area(
    model, model_name, threshold, notice_slot, metric_slot
):
    state = st.session_state

    if state.get("video_final_pending"):
        state["announce"] = _final_announcement()
        state["video_final_pending"] = False

    if state.get("video_stop_pending"):
        state["announce"] = _final_announcement("Stopped.")
        state["video_stop_pending"] = False

    playing = bool(state["video_playing"])
    stop_requested = bool(state["video_stop_requested"])
    ended = bool(state["video_ended"])
    started = bool(state["video_started"])
    source_error = bool(state["video_error"])

    if source_error:
        notice_slot.markdown(
            _source_failure_notice(state["video_error"]), unsafe_allow_html=True
        )

    start_label = "Start again" if (started or ended) and not playing else "Start"
    stop_label = "Stopping..." if playing and stop_requested else "Stop"

    with st.container(key="run_controls"):
        left, right = st.columns(2)
        with left:
            st.button(
                start_label,
                key="start_video",
                type="primary",
                width="stretch",
                disabled=playing
                or model is None
                or not state["video_tmp_path"],
                on_click=_start_video,
            )
        with right:
            st.button(
                stop_label,
                key="stop_video",
                type="secondary",
                width="stretch",
                disabled=not playing,
                on_click=_request_stop,
            )

    if not state["video_tmp_path"] or source_error:
        _render_status_node()
        return

    with st.container(key="frame_slot"):
        frame_slot = st.empty()

    def render_state():
        if state["video_frame_b64"]:
            frame_slot.markdown(
                video_frame_html(
                    state["video_frame_b64"], int(state["video_det_count"] or 0)
                ),
                unsafe_allow_html=True,
            )

        if state["video_frame_b64"] or state["video_started"] or state["video_ended"]:
            segments, _, _ = _metric_segments_for_video()
            if state["video_playing"] and state["video_stop_requested"]:
                status_word, status_class = "Stopping...", "stopping"
            elif state["video_playing"]:
                status_word, status_class = "Running", "running"
            elif state["video_ended"] or state["video_started"]:
                status_word, status_class = "Stopped", "stopped"
            else:
                status_word, status_class = None, "stopped"
            metric_slot.markdown(
                metric_html(segments, status_word, status_class),
                unsafe_allow_html=True,
            )
        elif state["video_playing"]:
            metric_slot.markdown(
                '<div class="metric-card running">'
                '<span class="metric-status">'
                '<span class="live-dot" aria-hidden="true"></span>'
                "<span>Running</span></span></div>",
                unsafe_allow_html=True,
            )

    render_state()

    playing_at_render = bool(state["video_playing"]) and not bool(
        state["video_stop_requested"]
    )

    if playing_at_render:
        _run_video_chunk(model, model_name, threshold)
        render_state()

    scores = state["video_detections"] or []
    if len(scores) > 4:
        with st.expander("Detection scores"):
            st.markdown(
                ", ".join(
                    "smoke {:.2f}".format(float(score)) for score in scores
                )
            )

    if state["video_playing"] and state["video_stop_requested"]:
        state["video_playing"] = False
        state["video_stop_requested"] = False
        state["video_ended"] = True
        state["video_stop_pending"] = True
        _render_status_node()
        st.rerun()
    elif state["video_playing"]:
        _render_status_node()
        st.rerun()
    elif playing_at_render:
        _render_status_node()
        st.rerun()
    else:
        _render_status_node()

def main():
    st.set_page_config(
        page_title="Wildfire Smoke Detection",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _init_state()

    with st.sidebar:
        st.markdown(
            '<div class="wordmark">Wildfire Smoke<br>Detection</div>'
            '<p class="wordmark-sub">Pick a model, or compare both, then load '
            "a photo or a video.</p>",
            unsafe_allow_html=True,
        )

        with st.container(key="rail_model"):
            st.markdown(
                '<p class="section-label">Model</p>', unsafe_allow_html=True
            )
            model_name = st.radio(
                "Model",
                MODEL_OPTIONS,
                key="model_name",
                label_visibility="collapsed",
            )

        compare_mode = model_name == COMPARE_OPTION
        cfg = MODEL_CONFIGS.get(model_name)
        card_slot = st.empty()
        if compare_mode:
            exists = all(
                os.path.exists(checkpoint_path(item))
                for item in MODEL_CONFIGS.values()
            )
            card_slot.markdown(compare_cards_html(), unsafe_allow_html=True)
        else:
            exists = os.path.exists(checkpoint_path(cfg))
            status, status_color = checkpoint_status(cfg)
            architecture = DETECTED_ARCH.get(model_name, cfg["description"])
            card_slot.markdown(
                model_card_html(
                    model_name,
                    status,
                    status_color,
                    architecture,
                    loading=exists and model_name not in DETECTED_ARCH,
                ),
                unsafe_allow_html=True,
            )

        with st.container(key="rail_threshold"):
            st.markdown(
                '<p class="section-label">Confidence threshold</p>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="threshold-value">{:.2f}</div>'.format(
                    float(st.session_state["threshold"])
                ),
                unsafe_allow_html=True,
            )
            threshold = st.slider(
                "Confidence threshold",
                0.05,
                0.95,
                step=0.05,
                key="threshold",
                label_visibility="collapsed",
            )

        cpu_line = (
            "<span>Running on CPU</span>"
            if str(DEVICE) == "cpu"
            else ""
        )
        st.markdown(
            '<div class="device-caption">'
            "<span>Device: <strong>{}</strong></span>{}"
            "</div>".format(DEVICE, cpu_line),
            unsafe_allow_html=True,
        )

    with st.container(key="workspace"):
        _render_intro()
        notice_slot = st.empty()

        uploaded = st.session_state.get("source_file")
        kind = _source_kind(uploaded)

        if not exists:
            _reset_video(delete_file=True)
            _reset_photo_result()
            st.session_state["announce"] = ""
            missing = (
                [
                    item["path"]
                    for item in MODEL_CONFIGS.values()
                    if not os.path.exists(checkpoint_path(item))
                ]
                if compare_mode
                else [cfg["path"]]
            )
            missing_html = ", ".join(
                "<code>{}</code>".format(escape(path)) for path in missing
            )
            notice_slot.markdown(
                notice_html(
                    "Checkpoint file not found.",
                    "{} {} not found next to <code>GUI.py</code>. Download "
                    "{} as described in the README's pre-trained models "
                    "section, then place {} beside <code>GUI.py</code>.".format(
                        missing_html,
                        "was" if len(missing) == 1 else "were",
                        "it" if len(missing) == 1 else "them",
                        "it" if len(missing) == 1 else "them",
                    ),
                ),
                unsafe_allow_html=True,
            )
            _render_source_bar(uploaded, disabled=True)
            _render_status_node()
            return
        if compare_mode:
            compare_models = {}
            compare_errors = []
            for name in MODEL_CONFIGS:
                loaded, error = _load_model_cached(name)
                if error:
                    compare_errors.append((name, error))
                else:
                    compare_models[name] = loaded
            card_slot.markdown(compare_cards_html(), unsafe_allow_html=True)

            if compare_errors:
                _reset_video(delete_file=False)
                _reset_photo_result()
                st.session_state["announce"] = ""
                failed_html = ", ".join(
                    "<code>{}</code>".format(
                        escape(MODEL_CONFIGS[name]["path"])
                    )
                    for name, _ in compare_errors
                )
                notice_slot.markdown(
                    notice_html(
                        "The checkpoint could not be used.",
                        "{} could not be loaded. Open Details for the "
                        "exception, or download the file again from the "
                        "README's pre-trained models section, then retry.".format(
                            failed_html
                        ),
                    ),
                    unsafe_allow_html=True,
                )
                with st.expander("Details"):
                    for name, message in compare_errors:
                        st.markdown("**{}**".format(escape(name)))
                        st.code(message, language="text")
                if st.button(
                    "Retry", key="retry_checkpoint", type="secondary"
                ):
                    st.session_state["load_errors"] = {}
                    st.session_state["load_error_keys"] = {}
                    _build_model.clear()
                    st.rerun()
                _render_source_bar(uploaded, disabled=True)
                _render_status_node()
                return
        else:
            model, load_error = _load_model_cached(model_name)
            final_status, final_color = checkpoint_status(cfg)
            card_slot.markdown(
                model_card_html(
                    model_name,
                    final_status,
                    final_color,
                    DETECTED_ARCH.get(model_name, cfg["description"]),
                ),
                unsafe_allow_html=True,
            )

            if load_error:
                _reset_video(delete_file=False)
                _reset_photo_result()
                st.session_state["announce"] = ""
                notice_slot.markdown(
                    notice_html(
                        "The checkpoint could not be used.",
                        "<code>{}</code> is present but could not be loaded. "
                        "Open Details for the exception, or download the file "
                        "again from the README's pre-trained models section, "
                        "then retry.".format(escape(cfg["path"])),
                    ),
                    unsafe_allow_html=True,
                )
                with st.expander("Details"):
                    st.code(load_error, language="text")
                if st.button(
                    "Retry", key="retry_checkpoint", type="secondary"
                ):
                    st.session_state["load_errors"] = {}
                    st.session_state["load_error_keys"] = {}
                    _build_model.clear()
                    st.rerun()
                _render_source_bar(uploaded, disabled=True)
                _render_status_node()
                return

        _sync_selection(model_name, kind)

        if kind == "video":
            _prepare_video(uploaded)
        else:
            _prepare_photo(uploaded)

        if kind == "image" and compare_mode:
            photo_needs_run = _compare_needs_run(uploaded, threshold)
        elif kind == "image":
            photo_needs_run = _photo_needs_run(uploaded, model_name, threshold)
        else:
            photo_needs_run = False

        if kind == "image" and not compare_mode:
            if st.session_state["photo_decode_error"]:
                notice_slot.markdown(
                    notice_html(
                        "Could not decode this image.",
                        "<code>{}</code> could not be decoded. Try a PNG or a "
                        "re-saved JPG.".format(
                            escape(st.session_state["photo_file_name"] or "")
                        ),
                    ),
                    unsafe_allow_html=True,
                )

            if st.session_state["photo_error"]:
                notice_slot.markdown(
                    notice_html(
                        "The image could not be processed.",
                        "The detector raised an error. Details: <code>{}</code>.".format(
                            escape(st.session_state["photo_error"])
                        ),
                    ),
                    unsafe_allow_html=True,
                )
                if st.button("Retry", key="retry_photo", type="secondary"):
                    st.session_state["photo_error"] = None
                    st.session_state["photo_error_sig"] = None
                    st.rerun()

        if compare_mode and kind == "video":
            notice_slot.markdown(
                notice_html(
                    "Comparison supports photos only.",
                    "Choose RetinaNet or Baseline Model to process "
                    "<code>{}</code> as a video.".format(
                        escape(uploaded.name)
                    ),
                ),
                unsafe_allow_html=True,
            )

        metric_slot, detail_slot = _render_source_bar(
            uploaded, disabled=photo_needs_run
        )

        if compare_mode:
            if kind == "video":
                _render_status_node()
                return
            _render_compare_workspace(
                compare_models,
                threshold,
                notice_slot,
                metric_slot,
                detail_slot,
            )
            return

        if kind == "video":
            _render_video_area(
                model, model_name, threshold, notice_slot, metric_slot
            )
            return

        with st.container(key="frame_slot"):
            frame_slot = st.empty()

        if kind == "image" and st.session_state["photo_frame"] is not None:
            _render_photo_metric(
                model,
                frame_slot,
                metric_slot,
                detail_slot,
                model_name,
                threshold,
            )
        else:
            frame_slot.markdown(photo_empty_html(), unsafe_allow_html=True)
            metric_slot.markdown(empty_metric_html(), unsafe_allow_html=True)
        _render_status_node()

if __name__ == "__main__":
    main()

