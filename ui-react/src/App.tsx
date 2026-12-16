import { CSSProperties, FormEvent, Fragment, useEffect, useMemo, useRef, useState } from "react";
import { showInSearchVideoOptions, videoTitle } from "./videoTitles";
import { selectHighlights } from "./highlightSelection";

import { resolveSearchRecording, playbackOffsets, displayOffsets } from "./searchPlayback";
import { groupBehaviorEvents, type EventPosition } from "./eventGroups";

type Screen = "live" | "recordings" | "search" | "chunkPlayback" | "searchPlayback" | "profile";
type Theme = "dark" | "light";
type TimeFilter = "all" | "오전" | "오후" | "저녁" | "야간";
type SuggestionStatus = "idle" | "loading" | "ready" | "fallback";

type Tag = {
  icon: string;
  label: string;
};

type Recording = {
  id: string;
  time: string;
  duration: string;
  period?: Exclude<TimeFilter, "all">;
  thumb: number;
  motion: "낮음" | "보통" | "높음";
  tags: Tag[];
  note?: string;
  recordingDate?: string;
  recordedAt?: string;
  startSeconds?: number;
  playbackStartSeconds?: number;
  durationSeconds?: number;
  videoId?: string;
  videoUrl?: string;
  thumbnailUrl?: string;
};

// 같은 원본 영상의 1분 단위 청크를 하나로 묶은 목록 항목.
type VideoGroup = {
  id: string;
  videoId?: string;
  chunks: Recording[];
  totalSeconds: number;
};

type SearchResult = {
  id: string;
  time: string;
  clockTime?: string;
  displayDateTime?: string;
  dateLabel?: string;
  offsetLabel?: string;
  chunkLabel?: string;
  duration: string;
  score: number;
  matchLevel?: string;
  note: string;
  thumb: number;
  objects: Tag[];
  startSeconds?: number;
  playbackStartSeconds?: number;
  playbackEndSeconds?: number;
  displayStartSeconds?: number;
  displayEndSeconds?: number;
  recordingId?: string;
  seekStartSeconds?: number;
  seekEndSeconds?: number;
  videoId?: string;
  videoUrl?: string;
  thumbnailUrl?: string;
  s3Key?: string;
  framePath?: string;
  eventStart?: number;
  eventEnd?: number;
  representativeTimestamp?: number;
  summary?: string;
  mergedCount?: number;
  stepFrames?: StepFrame[];
  timelineSeconds?: number;
  matchedSceneCount?: number;
  relatedScenes?: SearchResult[];
  scenesExpanded?: boolean;
};

type StepFrame = {
  url: string;
  timestamp: number;
};

type PlaybackSegment = {
  videoUrl: string;
  startAtSeconds: number;
  endAtSeconds: number;
};

type ApiSearchFrame = {
    video_id?: string;
    timestamp?: number;
    score?: number;
    match_level?: string;
    object_labels?: string | string[];
    frame_id?: string;
    frame_path?: string;
    s3_key?: string;
    source_event_id?: number | string;
    event_start?: number;
    event_end?: number;
    representative_timestamp?: number;
    playback_start?: number;
    playback_end?: number;
    merged_frame_count?: number;
    summary?: string;
    merged_count?: number;
    step_frames?: Array<{ s3_key?: string; timestamp?: number }>;
    matched_scene_count?: number;
    related_scenes?: ApiSearchFrame[];
};

type AggregateInterval = {
  video_id: string;
  start_time: number;
  end_time: number;
  event_ids?: Array<number | string | null>;
};

type AggregateResult = {
  action: string;
  metric: string;
  count: number;
  count_basis: string;
  recording_date?: string | null;
  time_range?: { start_hour: number; end_hour: number } | null;
  intervals: AggregateInterval[];
};

type Followup = {
  query: string;
  video_id: string;
  source_event_id: number | null;
  recording_date: string | null;
  time_range: { start_hour: number; end_hour: number } | null;
};

type ApiQueryResult = {
  followups?: Followup[];
  answer?: string;
  clarification?: {
    question: string;
    options: { label: string; query: string }[];
  } | null;
  query_type?: "sequence" | "search" | "state" | "intervals" | "recommendation" | "incident";
  video_candidates?: string[];
  sequence_intent?: "timeline" | "first" | "last" | "before" | "after";
  results?: ApiSearchFrame[];
  evidence_items?: ApiQueryResult["results"];
  total_event_count?: number;
  excluded_event_count?: number;
  aggregate_result?: AggregateResult | null;
  behavior_events?: BehaviorEvent[];
  used_llm?: boolean;
};

type ApiChunk = {
  id: string;
  s3_key: string;
  video_id: string;
  filename: string;
  chunk_index: number;
  start_seconds: number;
  duration_seconds: number;
  recorded_at?: string | null;
  recording_date?: string | null;
  time_label?: string | null;
  time_kind?: "capture" | "offset";
  period?: Exclude<TimeFilter, "all"> | null;
  size: number;
  last_modified?: string | null;
  url: string;
  media_path?: string;
  thumbnail_url?: string | null;
  thumbnail_media_path?: string | null;
};

type ApiChunksResult = {
  count: number;
  chunks: ApiChunk[];
};

type BehaviorFrame = {
  s3_key?: string;
  timestamp?: number;
};

type BehaviorEvent = {
  id: number | string;
  video_id?: string;
  start_time?: number;
  end_time?: number;
  subject?: string;
  action?: string;
  target_object?: string;
  summary?: string;
  duration?: number;
  repeat_count?: number;
  confidence?: number;
  interestingness?: number;
  evidence?: unknown[];
  source_frames?: BehaviorFrame[];
  demo?: boolean;
};

type ApiBehaviorEventsResult = {
  count: number;
  events: BehaviorEvent[];
};

type UserQuery = {
  query: string;
  count?: number;
  created_at?: string;
  last_searched_at?: string;
};

type ApiSuggestionsResult = {
  questions?: string[];
  question_sources?: SuggestedQuestion[];
  behavior_events?: BehaviorEvent[];
  indexed_frame_count?: number;
  top_queries?: UserQuery[];
  recent_queries?: UserQuery[];
};

type SuggestedQuestion = {
  question: string;
  source_event_id?: number | string | null;
  event_start?: number | null;
  event_end?: number | null;
};

const defaultPetName = "코코";
const defaultUserName = "마이";
const defaultPetAvatar = "🐕";
const petAvatarOptions = ["🐕", "🐈", "🐦", "🐰", "🐹", "🐢", "🐠", "🦜"];
const defaultBehaviorQuestions = new Set([
  "가장 오래 이어진 행동은 무엇인가요?",
  "같은 행동이 반복된 구간이 있나요?",
  "특정 물체 근처에 오래 머문 장면이 있나요?",
  "움직임이 많았던 장면은 언제였나요?",
  "확인해볼 만한 행동이 있었나요?",
]);

const gradients = [
  "linear-gradient(135deg,#3a2e24,#241c16)",
  "linear-gradient(140deg,#2f3a31,#1b241d)",
  "linear-gradient(135deg,#3a3522,#241f14)",
  "linear-gradient(160deg,#342a3c,#1d1826)",
  "linear-gradient(135deg,#3b2824,#241614)",
  "linear-gradient(150deg,#2a343c,#161f24)",
];

// 녹화 청크 목록 재시도 간격. 합계 약 1분으로 Cloud Run 콜드 스타트(약 30초)를 넘긴다.
const CHUNK_RETRY_DELAYS_MS = [2000, 4000, 8000, 15000, 15000, 15000];

const recordings: Recording[] = [
  { id: "demo-0705", time: "07:05", duration: "5:00", period: "오전", thumb: 3, motion: "낮음", recordingDate: "2026-06-16", tags: [{ icon: "🐶", label: "dog" }, { icon: "🛏️", label: "bed" }] },
  { id: "demo-0830", time: "08:30", duration: "5:00", period: "오전", thumb: 0, motion: "보통", recordingDate: "2026-06-16", tags: [{ icon: "🐶", label: "dog" }, { icon: "🥣", label: "bowl" }] },
  { id: "demo-0910", time: "09:10", duration: "5:00", period: "오전", thumb: 1, motion: "높음", recordingDate: "2026-06-16", tags: [{ icon: "🐶", label: "dog" }, { icon: "💧", label: "water" }] },
  { id: "demo-1230", time: "12:30", duration: "5:00", period: "오후", thumb: 2, motion: "보통", recordingDate: "2026-06-16", tags: [{ icon: "🐶", label: "dog" }, { icon: "🥣", label: "bowl" }] },
  { id: "demo-1345", time: "13:45", duration: "5:00", period: "오후", thumb: 0, motion: "높음", recordingDate: "2026-06-16", tags: [{ icon: "🐶", label: "dog" }, { icon: "🧍", label: "person" }, { icon: "🛋️", label: "couch" }] },
  { id: "demo-1420", time: "14:20", duration: "5:00", period: "오후", thumb: 4, motion: "높음", recordingDate: "2026-06-16", tags: [{ icon: "🐶", label: "dog" }, { icon: "🥣", label: "bowl" }] },
  { id: "demo-1740", time: "17:40", duration: "5:00", period: "저녁", thumb: 1, motion: "보통", recordingDate: "2026-06-16", tags: [{ icon: "🐶", label: "dog" }, { icon: "🚪", label: "door" }] },
  { id: "demo-1945", time: "19:45", duration: "5:00", period: "저녁", thumb: 4, motion: "높음", recordingDate: "2026-06-16", tags: [{ icon: "🐶", label: "dog" }, { icon: "🧍", label: "person" }, { icon: "🥣", label: "bowl" }] },
  { id: "demo-2130", time: "21:30", duration: "5:00", period: "야간", thumb: 5, motion: "낮음", recordingDate: "2026-06-16", tags: [{ icon: "🐶", label: "dog" }, { icon: "🛋️", label: "couch" }] },
  { id: "demo-2310", time: "23:10", duration: "5:00", period: "야간", thumb: 3, motion: "낮음", recordingDate: "2026-06-16", tags: [{ icon: "🐶", label: "dog" }, { icon: "🛏️", label: "bed" }] },
];

const demoUserId = "kidog-demo";

function Icon({ children, filled = false }: { children: string; filled?: boolean }) {
  return (
    <span className="material-symbols-rounded icon" style={{ fontVariationSettings: filled ? "'FILL' 1" : "'FILL' 0" }}>
      {children}
    </span>
  );
}

function PawMark({ className = "" }: { className?: string }) {
  return (
    <svg className={`paw-mark ${className}`} viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <ellipse cx="24" cy="31.5" rx="12.5" ry="10.5" fill="currentColor" />
      <ellipse cx="8.5" cy="21" rx="5.6" ry="6.6" fill="currentColor" />
      <ellipse cx="19.5" cy="10.5" rx="6" ry="7" fill="currentColor" />
      <ellipse cx="31.5" cy="10.5" rx="6" ry="7" fill="currentColor" />
      <ellipse cx="40.5" cy="22.5" rx="5.4" ry="6.4" fill="currentColor" />
    </svg>
  );
}

function tagList(tags: Tag[]) {
  return tags.map((tag) => (
    <span className="tag" key={`${tag.icon}-${tag.label}`}>
      <span>{tag.icon}</span>
      {tag.label}
    </span>
  ));
}

function timeToPercent(time: string) {
  const [hour, minute] = time.split(":").map(Number);
  return ((hour + minute / 60) / 24) * 100;
}

function formatSeconds(seconds: number) {
  const safeSeconds = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
  const minute = Math.floor(safeSeconds / 60);
  const second = Math.floor(safeSeconds % 60);
  return `${String(minute).padStart(2, "0")}:${String(second).padStart(2, "0")}`;
}

function formatDateLabel(date?: string) {
  if (!date) return undefined;

  const [year, month, day] = date.split("-").map(Number);
  if (!year || !month || !day) return date;

  return `${year}.${String(month).padStart(2, "0")}.${String(day).padStart(2, "0")}`;
}

function formatLiveDateTime(date: Date) {
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  const hour = String(date.getHours()).padStart(2, "0");
  const minute = String(date.getMinutes()).padStart(2, "0");
  const second = String(date.getSeconds()).padStart(2, "0");

  return `${year}.${month}.${day} ${hour}:${minute}:${second}`;
}

function formatDuration(seconds: number) {
  const safeSeconds = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
  const minute = Math.floor(safeSeconds / 60);
  const second = Math.floor(safeSeconds % 60);
  return `${minute}:${String(second).padStart(2, "0")}`;
}

function durationToSeconds(duration?: string) {
  if (!duration) return undefined;

  const [minute, second = "0"] = duration.split(":");
  const totalSeconds = Number(minute) * 60 + Number(second);
  return Number.isFinite(totalSeconds) ? totalSeconds : undefined;
}

function addSecondsToClockTime(time: string, seconds: number) {
  const [hour, minute, second = 0] = time.split(":").map(Number);
  if (![hour, minute, second].every(Number.isFinite)) return formatSeconds(seconds);

  const totalSeconds = (((hour * 60 + minute) * 60 + second) + Math.max(0, Math.floor(seconds))) % (24 * 60 * 60);
  const nextHour = Math.floor(totalSeconds / 3600);
  const nextMinute = Math.floor((totalSeconds % 3600) / 60);
  const nextSecond = totalSeconds % 60;

  const base = `${String(nextHour).padStart(2, "0")}:${String(nextMinute).padStart(2, "0")}`;
  return time.split(":").length === 3 || nextSecond > 0
    ? `${base}:${String(nextSecond).padStart(2, "0")}` : base;
}

function captureDateTime(recordedAt: string, seconds: number) {
  const date = new Date(Date.parse(recordedAt) + Math.max(0, Math.floor(seconds)) * 1000);
  if (Number.isNaN(date.getTime())) return undefined;
  const parts = new Intl.DateTimeFormat("en-US", {
    timeZone: "Asia/Seoul", year: "numeric", month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23",
  }).formatToParts(date);
  const value = (type: string) => parts.find((part) => part.type === type)?.value ?? "";
  return { dateLabel: `${value("year")}.${value("month")}.${value("day")}`,
    clockTime: `${value("hour")}:${value("minute")}:${value("second")}` };
}

function resultDateTime(recording: Recording | undefined, localSeconds: number, videoSeconds: number) {
  const offset = Math.max(0, Math.floor(localSeconds));
  const hasCaptureTime = Boolean(recording?.recordedAt);
  const capture = recording?.recordedAt ? captureDateTime(recording.recordedAt, offset) : undefined;
  const clockTime = formatSeconds(videoSeconds);
  const dateLabel = hasCaptureTime ? capture?.dateLabel ?? formatDateLabel(recording?.recordingDate) : undefined;

  return {
    clockTime,
    dateLabel,
    displayDateTime: `영상 시작 후 ${clockTime}`,
    offsetLabel: `영상 시작 후 ${clockTime}`,
    chunkLabel: undefined,
  };
}

function formatHour(hour: number) {
  return `${String(hour).padStart(2, "0")}:00`;
}

function formatHourRange(startHour: number, endHour: number) {
  if (startHour === 0 && endHour === 24) return "전체 시간";
  return `${formatHour(startHour)} - ${formatHour(endHour)}`;
}

function labelsToTags(labels?: string | string[]): Tag[] {
  if (!labels) return [{ icon: "🐶", label: "scene" }];
  const values = Array.isArray(labels) ? labels : labels.split(",");
  return values
    .map((label) => label.trim())
    .filter(Boolean)
    .slice(0, 3)
    .map((label) => ({ icon: label.toLowerCase().includes("dog") ? "🐶" : "•", label }));
}

function mapApiResults(payload: ApiQueryResult, items: Recording[] = []): SearchResult[] {
  const results = payload.evidence_items ?? payload.results ?? [];
  return results.map((result, index) => {
    const seconds = Number(result.representative_timestamp ?? result.timestamp ?? 0);
    const playbackStart = Number(result.playback_start ?? seconds);
    const playbackEnd = result.playback_end !== undefined ? Number(result.playback_end) : undefined;
    const { recording, chunkRelative, chunkStartSeconds } = resolveSearchRecording(result, items);
    const frameImageUrl = (s3Key?: string) => s3Key ? mediaUrl(`/media/s3?key=${encodeURIComponent(s3Key)}&w=${THUMBNAIL_WIDTH}`) : undefined;
    const frameThumbnailUrl = frameImageUrl(result.s3_key);
    const stepFrames: StepFrame[] = (result.step_frames ?? []).flatMap((frame) => {
      const url = frameImageUrl(frame.s3_key);
      return url ? [{ url, timestamp: Number(frame.timestamp ?? 0) }] : [];
    });
    // 검색한 순간의 썸네일을 우선해 카드와 재생 장면을 일치시킨다.
    const thumbnailUrl = frameThumbnailUrl || recording?.thumbnailUrl;
    const offsets = playbackOffsets(playbackStart, playbackEnd, recording?.startSeconds ?? 0, chunkRelative);
    const display = displayOffsets(seconds, playbackStart, playbackEnd, chunkStartSeconds, chunkRelative);
    const dateTime = resultDateTime(recording, chunkRelative ? seconds : seconds - (recording?.startSeconds ?? 0), display.moment);
    const playbackStartSeconds = offsets.start;
    const playbackEndSeconds = offsets.end;
    const eventStart = result.event_start;
    const eventEnd = result.event_end;
    const noteParts = [];

    if (playbackEnd !== undefined) {
      noteParts.push(`영상 구간: ${formatSeconds(display.start)}~${formatSeconds(display.end!)}`);
    }
    if (Number(result.merged_frame_count) > 1) {
      noteParts.push(`인접 프레임 ${result.merged_frame_count}개 통합`);
    }
    if (Number(result.matched_scene_count) > 1) {
      noteParts.push(`같은 영상의 관련 장면 ${result.matched_scene_count}개`);
    }

    const relatedScenes = result.related_scenes?.map((scene, sceneIndex) => {
      const sceneResult = mapApiResults({ results: [{ ...scene, related_scenes: undefined }] }, items)[0];
      return { ...sceneResult, id: scene.frame_id ?? `${result.frame_id ?? `api-result-${index}`}-scene-${sceneIndex}` };
    });

    // Multiple sequence events can cite the same representative frame. Each
    // step still needs its own UI identity so only the selected row is active.
    const resultId = (payload.query_type && payload.query_type !== "search") || payload.aggregate_result
      ? `${payload.aggregate_result ? "aggregate" : payload.query_type}-${result.video_id ?? "video"}-${result.source_event_id ?? result.frame_id ?? "frame"}-${index}`
      : result.frame_id ?? `api-result-${index}`;

    return {
      id: resultId,
      time: dateTime.clockTime,
      clockTime: dateTime.clockTime,
      displayDateTime: dateTime.displayDateTime,
      dateLabel: dateTime.dateLabel,
      offsetLabel: dateTime.offsetLabel,
      chunkLabel: dateTime.chunkLabel,
      duration: formatDuration(Math.max(0, (playbackEndSeconds ?? playbackStartSeconds + 10) - playbackStartSeconds)),
      score: result.score ?? 0,
      matchLevel: result.match_level,
      note: noteParts.join(" · ") || (result.object_labels ? `감지 객체: ${result.object_labels}` : "검색어와 유사한 장면"),
      thumb: index % gradients.length,
      objects: labelsToTags(result.object_labels),
      startSeconds: seconds,
      playbackStartSeconds,
      playbackEndSeconds,
      displayStartSeconds: display.start,
      displayEndSeconds: display.end,
      recordingId: recording?.id,
      seekStartSeconds: playbackStart,
      seekEndSeconds: playbackEnd,
      videoId: result.video_id,
      videoUrl: recording?.videoUrl,
      thumbnailUrl,
      summary: result.summary,
      mergedCount: result.merged_count,
      stepFrames,
      s3Key: result.s3_key,
      framePath: result.frame_path,
      eventStart,
      eventEnd,
      representativeTimestamp: seconds,
      timelineSeconds: display.start,
      matchedSceneCount: result.matched_scene_count,
      relatedScenes,
    };
  });
}

const recordingDurationCache = new Map<string, Promise<number | undefined>>();

function loadRecordingDuration(recording: Recording): Promise<number | undefined> {
  if (!recording.videoUrl) return Promise.resolve(undefined);
  const cacheKey = recording.id || recording.videoUrl;
  const cached = recordingDurationCache.get(cacheKey);
  if (cached) return cached;

  const durationPromise = new Promise<number | undefined>((resolve) => {
    const video = document.createElement("video");
    video.preload = "metadata";

    let settled = false;
    const finish = (duration?: number) => {
      if (settled) return;
      settled = true;
      window.clearTimeout(timeoutId);
      video.removeEventListener("loadedmetadata", onLoadedMetadata);
      video.removeEventListener("error", onError);
      video.removeAttribute("src");
      video.load();
      resolve(duration);
    };
    const onLoadedMetadata = () => finish(
      Number.isFinite(video.duration) && video.duration > 0 ? video.duration : undefined,
    );
    const onError = () => finish(undefined);
    const timeoutId = window.setTimeout(() => finish(undefined), 15000);

    video.addEventListener("loadedmetadata", onLoadedMetadata, { once: true });
    video.addEventListener("error", onError, { once: true });
    video.src = recording.videoUrl!;
    video.load();
  });

  recordingDurationCache.set(cacheKey, durationPromise);
  return durationPromise;
}

async function clampResultsToMediaDuration(results: SearchResult[], items: Recording[]): Promise<SearchResult[]> {
  return Promise.all(results.map(async (result) => {
    const relatedScenes: SearchResult[] | undefined = result.relatedScenes
      ? await clampResultsToMediaDuration(result.relatedScenes, items)
      : undefined;
    const recording = items.find((item) => item.id === result.recordingId);
    if (!recording || result.playbackEndSeconds === undefined) return { ...result, relatedScenes };

    const mediaDuration = await loadRecordingDuration(recording);
    if (mediaDuration === undefined) return { ...result, relatedScenes };

    const playbackStart = result.playbackStartSeconds ?? 0;
    const playbackEnd = Math.min(result.playbackEndSeconds, mediaDuration);
    if (playbackEnd >= result.playbackEndSeconds) return { ...result, relatedScenes };

    const displayEnd = (result.displayStartSeconds ?? playbackStart) - playbackStart + playbackEnd;
    const updatedNote = result.note.replace(
      /영상 구간: [^·]+/,
      `영상 구간: ${formatSeconds(result.displayStartSeconds ?? playbackStart)}~${formatSeconds(displayEnd)}`,
    );
    return {
      ...result,
      note: updatedNote,
      duration: formatDuration(Math.max(0, playbackEnd - playbackStart)),
      playbackEndSeconds: playbackEnd,
      displayEndSeconds: displayEnd,
      relatedScenes,
    };
  }));
}

function nextRecording(current: Recording, items: Recording[]): Recording | undefined {
  const match = current.id.match(/^(.*_)(\d{3})(\.mp4)$/i);
  if (!match) return undefined;
  const nextId = `${match[1]}${String(Number(match[2]) + 1).padStart(3, "0")}${match[3]}`;
  const duration = durationToSeconds(current.duration) ?? 60;
  return items.find((item) =>
    item.id === nextId
    && item.videoId === current.videoId
    && item.startSeconds === (current.startSeconds ?? 0) + duration
  );
}

function searchPlaybackSegments(result: SearchResult, items: Recording[]): PlaybackSegment[] {
  let recording = items.find((item) => item.id === result.recordingId);
  if (!recording?.videoUrl) return [];

  let start = Math.max(0, result.playbackStartSeconds ?? 0);
  const requestedEnd = result.playbackEndSeconds ?? start + 10;
  let remaining = Math.max(0, requestedEnd - start);
  const segments: PlaybackSegment[] = [];

  while (recording?.videoUrl && remaining > 0) {
    const duration = durationToSeconds(recording.duration) ?? 60;
    const end = Math.min(duration, start + remaining);
    if (end > start) {
      segments.push({ videoUrl: recording.videoUrl, startAtSeconds: start, endAtSeconds: end });
      remaining -= end - start;
    }
    if (remaining <= 0) break;
    recording = nextRecording(recording, items);
    start = 0;
  }

  return segments;
}

// 행동 기록이나 원본 영상으로 확인한 결과. 점수가 검색어 유사도가 아니라서 유사도처럼 다루지 않는다.
const MATCH_LABELS: Record<string, string> = {
  incident_candidate: "사고 후보",
  recommended_scene: "추천",
  state_scene: "관찰 장면",
  behavior_event: "행동 기록",
  related_event: "관련 기록",
  interpretive_context: "참고 장면",
  verified_video: "영상 확인",
  verified_start_state: "영상 확인",
};

// 답변 문장에 섞인 영상 ID는 화면에서 쓰는 영상 이름으로 바꿔 보여준다.
function nameVideosInAnswer(answer: string, results: SearchResult[]) {
  return results.reduce((text, { videoId }) => {
    if (!videoId || videoTitle(videoId) === videoId) return text;
    return text.split(`${videoId} `).join(`${videoTitle(videoId)} 영상 `);
  }, answer);
}

const FIRST_SCENES_TOP_K = 10;
const MORE_SCENES_TOP_K = 50;

function pickRelevantResults(items: SearchResult[]) {
  // 이미 일치가 확인된 결과는 점수 차이로 숨기지 않는다. 답변이 말한 장면이 모두 보여야 한다.
  if (items.every((item) => MATCH_LABELS[item.matchLevel ?? ""])) return items;

  const sortedItems = [...items].sort((a, b) => b.score - a.score).slice(0, 3);
  const topScore = sortedItems[0]?.score;

  if (topScore === undefined) return [];

  const closeScoreCutoff = Math.max(topScore - 0.03, topScore * 0.9);
  const relevantItems = sortedItems.filter((item) => item.score >= closeScoreCutoff);

  return relevantItems.length > 0 ? relevantItems : sortedItems.slice(0, 1);
}

function _suggestionSourceMap(items: SuggestedQuestion[], visibleQuestions: string[]) {
  const visibleSet = new Set(visibleQuestions);
  const sourceMap: Record<string, SuggestedQuestion> = {};

  for (const item of items) {
    if (!item.question || !visibleSet.has(item.question)) continue;
    sourceMap[item.question] = item;
  }

  return sourceMap;
}

function mediaUrl(mediaPath?: string | null, fallbackUrl?: string | null) {
  if (mediaPath) return mediaPath.startsWith("/api/") ? mediaPath : `/api${mediaPath}`;
  return fallbackUrl || undefined;
}

// 카드 썸네일은 원본(1920px, 약 650KB) 대신 서버에서 줄인 이미지를 받는다.
const THUMBNAIL_WIDTH = 640;

function resizedThumbnailUrl(url?: string) {
  if (!url || !url.includes("/media/s3?key=") || url.includes("&w=")) return url;
  return `${url}&w=${THUMBNAIL_WIDTH}`;
}

function dateKey(year: number, month: number, day: number) {
  return `${year}-${String(month).padStart(2, "0")}-${String(day).padStart(2, "0")}`;
}

function dateParts(dateISO?: string) {
  if (!dateISO) return null;
  const [year, month, day] = dateISO.split("-").map(Number);
  if (!year || !month || !day) return null;
  return { year, month, day };
}

function getWeekDays(year: number, month: number, day: number) {
  const selectedDate = new Date(year, month - 1, day);
  const mondayOffset = selectedDate.getDay() === 0 ? -6 : 1 - selectedDate.getDay();
  const formatter = new Intl.DateTimeFormat("ko-KR", { weekday: "short" });

  return Array.from({ length: 7 }, (_, index) => {
    const date = new Date(selectedDate);
    date.setDate(selectedDate.getDate() + mondayOffset + index);

    return {
      year: date.getFullYear(),
      month: date.getMonth() + 1,
      day: date.getDate(),
      weekday: formatter.format(date).replace("요일", ""),
    };
  });
}

function mapApiChunks(payload: ApiChunksResult): Recording[] {
  return (payload.chunks ?? [])
    .filter((chunk) => {
      const identity = `${chunk.video_id} ${chunk.filename} ${chunk.s3_key}`.toLowerCase();
      return !identity.includes("cat5min");
    })
    .map((chunk, index) => ({
    id: chunk.id,
    time: chunk.time_label || formatSeconds(chunk.start_seconds),
    duration: formatDuration(chunk.duration_seconds),
    period: chunk.period || undefined,
    thumb: index % gradients.length,
    motion: "보통",
    tags: [
      { icon: "🎬", label: videoTitle(chunk.video_id) },
      { icon: "☁️", label: "GCS chunk" },
    ],
    note: videoTitle(chunk.video_id),
    recordingDate: chunk.recording_date || undefined,
    recordedAt: chunk.recorded_at || undefined,
    startSeconds: chunk.start_seconds,
    durationSeconds: chunk.duration_seconds,
    videoId: chunk.video_id,
    videoUrl: mediaUrl(chunk.media_path, chunk.url),
    thumbnailUrl: resizedThumbnailUrl(mediaUrl(chunk.thumbnail_media_path, chunk.thumbnail_url)),
  }));
}

// videoId가 같은 청크를 한 영상으로 묶는다. videoId가 없는 청크는 각각 따로 둔다. 청크는 시작 위치 순으로 정렬한다.
function groupRecordingsByVideo(items: Recording[]): VideoGroup[] {
  const groups = new Map<string, Recording[]>();
  items.forEach((item) => {
    const key = item.videoId ? `video:${item.videoId}` : `chunk:${item.id}`;
    groups.set(key, [...(groups.get(key) ?? []), item]);
  });
  return [...groups.entries()].map(([key, chunks]) => {
    const sorted = [...chunks].sort((a, b) => (a.startSeconds ?? 0) - (b.startSeconds ?? 0));
    return {
      id: key,
      videoId: sorted[0].videoId,
      chunks: sorted,
      totalSeconds: sorted.reduce((sum, chunk) => sum + (chunk.durationSeconds ?? 60), 0),
    };
  });
}

function formatTotalDuration(seconds: number) {
  if (seconds < 90) return `약 ${Math.max(1, Math.round(seconds))}초`;
  return `약 ${Math.round(seconds / 60)}분`;
}

function chunkStem(recording: Recording) {
  return recording.id.split("/").at(-1)?.replace(/\.mp4$/i, "") || recording.id;
}

function behaviorTitle(event: BehaviorEvent) {
  const action = event.action || "행동";
  const target = event.target_object ? ` · ${event.target_object}` : "";
  return `${action}${target}`;
}

function behaviorTimeLabel(event: BehaviorEvent, recording?: Recording) {
  const eventStart = event.start_time ?? 0;

  if (!recording) return formatSeconds(eventStart);

  const clipDuration = durationToSeconds(recording.duration);
  const chunkRelative = clipDuration !== undefined && eventStart <= clipDuration + 1;
  const offset = Math.max(0, chunkRelative ? eventStart : eventStart - (recording.startSeconds ?? 0));
  const eventEnd = event.end_time ?? eventStart + (event.duration ?? 0);
  const endOffset = Math.max(offset, chunkRelative ? eventEnd : eventEnd - (recording.startSeconds ?? 0));
  const displayEndOffset = clipDuration === undefined ? endOffset : Math.min(endOffset, clipDuration);
  const startLabel = recording.recordedAt
    ? addSecondsToClockTime(recording.time, offset)
    : formatSeconds((recording.startSeconds ?? 0) + offset);
  const endLabel = recording.recordedAt
    ? addSecondsToClockTime(recording.time, displayEndOffset)
    : formatSeconds((recording.startSeconds ?? 0) + displayEndOffset);

  const label = startLabel === endLabel ? startLabel : `${startLabel}-${endLabel}`;
  return recording.recordedAt ? label : `영상 ${label}`;
}

function behaviorVideoTimeLabel(event: BehaviorEvent) {
  const startTime = event.start_time;
  const endTime = event.end_time;

  if (startTime !== undefined && endTime !== undefined) {
    return `${Number(startTime).toFixed(1)}초 ~ ${Number(endTime).toFixed(1)}초`;
  }

  if (startTime !== undefined) {
    return `${Number(startTime).toFixed(1)}초`;
  }

  return "시간 정보 없음";
}

function eventMatchesRecording(event: BehaviorEvent, recording: Recording) {
  const recordingStem = chunkStem(recording);
  const frameHit = event.source_frames?.some((frame) => frame.s3_key?.includes(recordingStem));

  if (frameHit) return true;

  if (event.video_id && recording.videoId && event.video_id !== recording.videoId) return false;

  const recordingStart = recording.startSeconds ?? 0;
  const recordingEnd = recordingStart + 60;
  const eventStart = event.start_time ?? 0;
  const eventEnd = event.end_time ?? eventStart + (event.duration ?? 10);

  return eventStart < recordingEnd && eventEnd >= recordingStart;
}

function eventsForRecording(recording: Recording, events: BehaviorEvent[]) {
  return events.filter((event) => eventMatchesRecording(event, recording));
}

function eventsForVideo(videoId: string | undefined, events: BehaviorEvent[]) {
  if (!videoId) return [];
  return events.filter((event) => event.video_id === videoId);
}

/** 이벤트의 근거 프레임으로 청크를 찾아, 묶기에 쓸 위치를 만든다. */
function behaviorEventPosition(event: BehaviorEvent, recordings: Recording[]): EventPosition {
  const frame = event.source_frames?.find((item) => item.s3_key);
  if (!frame?.s3_key) return {};
  const chunkKey = frame.s3_key.split("/").at(-1)!.replace(/_frame_.*$/, "");
  const { recording, chunkRelative } = resolveSearchRecording({ video_id: event.video_id, s3_key: frame.s3_key }, recordings);
  return { chunkKey, chunkStartSeconds: chunkRelative ? recording?.startSeconds : undefined };
}

function groupEventsForDisplay(events: BehaviorEvent[], recordings: Recording[]) {
  return groupBehaviorEvents(events, (event) => behaviorEventPosition(event, recordings));
}

function scoreBehavior(event: BehaviorEvent) {
  return Math.round(((event.interestingness ?? event.confidence ?? 0.75) * 100));
}

export default function App() {
  const [theme, setTheme] = useState<Theme>("light");
  const [menuOpen, setMenuOpen] = useState(false);
  const [screen, setScreen] = useState<Screen>("search");
  const [userId] = useState(demoUserId);
  const [userName, setUserName] = useState(() => {
    const savedName = window.localStorage.getItem("kidogkidog_user_name");
    return savedName && savedName !== "도" ? savedName : defaultUserName;
  });
  const [petName, setPetName] = useState(() => window.localStorage.getItem("kidogkidog_pet_name") || defaultPetName);
  const [notificationBehavior, setNotificationBehavior] = useState(() => window.localStorage.getItem("kidogkidog_notification_behavior") || "");
  const [now, setNow] = useState(() => new Date());
  const [profileUserNameDraft, setProfileUserNameDraft] = useState(userName);
  const [profilePetNameDraft, setProfilePetNameDraft] = useState(petName);
  const [profileNotificationDraft, setProfileNotificationDraft] = useState(notificationBehavior);
  const [profileNotice, setProfileNotice] = useState("");
  const [notificationOpen, setNotificationOpen] = useState(false);
  const [hasUnreadNotification, setHasUnreadNotification] = useState(true);
  const [petAvatar, setPetAvatar] = useState(() => window.localStorage.getItem("kidogkidog_pet_avatar") || defaultPetAvatar);
  const [avatarPickerOpen, setAvatarPickerOpen] = useState(false);
  const [editingPetName, setEditingPetName] = useState(false);
  const [petNameDraft, setPetNameDraft] = useState(petName);
  const [selectedYear, setSelectedYear] = useState(2026);
  const [selectedMonth, setSelectedMonth] = useState(6);
  const [selectedDay, setSelectedDay] = useState(16);
  const [timeFilter, setTimeFilter] = useState<TimeFilter>("all");
  const [searchStartHour, setSearchStartHour] = useState(0);
  const [searchEndHour, setSearchEndHour] = useState(24);
  const [selectedSearchVideoId, setSelectedSearchVideoId] = useState("");
  const previousSearchVideoId = useRef("");
  const [query, setQuery] = useState("");
  const [submittedQuery, setSubmittedQuery] = useState("");
  const [resultQueryType, setResultQueryType] = useState<"sequence" | "search" | "aggregate">("search");
  const [aggregateResult, setAggregateResult] = useState<AggregateResult | null>(null);
  const [excludedEventCount, setExcludedEventCount] = useState(0);
  const [resultSequenceIntent, setResultSequenceIntent] = useState<ApiQueryResult["sequence_intent"]>("timeline");
  const [answer, setAnswer] = useState("");
  const [clarification, setClarification] = useState<ApiQueryResult["clarification"]>(null);
  const [clarificationDraft, setClarificationDraft] = useState("");
  const [results, setResults] = useState<SearchResult[]>([]);
  const [submitted, setSubmitted] = useState(false);
  // 대화처럼 쌓이는 지난 질문들(현재 질문은 위의 상태가 들고 있다).
  const [followups, setFollowups] = useState<Followup[]>([]);
  const [history, setHistory] = useState<PastTurnData[]>([]);
  const turnRef = useRef<HTMLDivElement | null>(null);
  // 기본은 전체 날짜. 날짜 하나로 고정하면 다른 날짜의 영상이 검색에서 보이지 않는다.
  const [searchAllDates, setSearchAllDates] = useState(true);
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [slowSearch, setSlowSearch] = useState(false);
  const [loading, setLoading] = useState(false);
  const [suggestions, setSuggestions] = useState<string[]>([]);
  const [suggestionSources, setSuggestionSources] = useState<Record<string, SuggestedQuestion>>({});
  const [activeSuggestionSource, setActiveSuggestionSource] = useState<SuggestedQuestion | null>(null);
  const [suggestionStatus, setSuggestionStatus] = useState<SuggestionStatus>("idle");
  const [suggestionNotice, setSuggestionNotice] = useState("");
  const [indexedFrameCount, setIndexedFrameCount] = useState<number | null>(null);
  const [topQueries, setTopQueries] = useState<UserQuery[]>([]);
  const [recordingsLoading, setRecordingsLoading] = useState(false);
  const [recordingsNotice, setRecordingsNotice] = useState("");
  const [recordingsFailed, setRecordingsFailed] = useState(false);
  const [recordingsRefreshToken, setRecordingsRefreshToken] = useState(0);
  const [reindexing, setReindexing] = useState(false);
  const [behaviorRefreshToken, setBehaviorRefreshToken] = useState(0);
  const [suggestionRefreshToken, setSuggestionRefreshToken] = useState(0);
  const [s3Recordings, setS3Recordings] = useState<Recording[]>([]);
  const [behaviorEvents, setBehaviorEvents] = useState<BehaviorEvent[]>([]);
  const [measuredSeconds, setMeasuredSeconds] = useState<Record<string, number>>({});
  const [apiNotice, setApiNotice] = useState("");
  const [videoChoices, setVideoChoices] = useState<string[] | null>(null);
  const [activeResult, setActiveResult] = useState<SearchResult | null>(null);
  const [playbackRevision, setPlaybackRevision] = useState(0);
  const [activeScene, setActiveScene] = useState<SearchResult | null>(null);
  const [loadingMoreScenes, setLoadingMoreScenes] = useState(false);
  const lastSearchRef = useRef<{ query: string; pinned: boolean } | null>(null);
  const [activeRecording, setActiveRecording] = useState<Recording>(recordings[0]);
  const recordingsRef = useRef<HTMLDivElement | null>(null);
  const resultsRef = useRef<HTMLDivElement | null>(null);
  const [searchRunId, setSearchRunId] = useState(0);

  useEffect(() => {
    if (window.localStorage.getItem("kidogkidog_user_name") === "도") {
      window.localStorage.setItem("kidogkidog_user_name", defaultUserName);
    }
  }, []);

  useEffect(() => {
    // 서버가 쉬고 있다 깨어날 때는 첫 검색이 수십 초 걸린다. 멈춘 것으로 보이지 않게 알려 준다.
    if (!loading) {
      setSlowSearch(false);
      return;
    }
    const timer = window.setTimeout(() => setSlowSearch(true), 8000);
    return () => window.clearTimeout(timer);
  }, [loading]);

  useEffect(() => {
    // 검색 결과는 검색창 아래 한참 떨어져 있어서, 검색을 시작하면 그 영역으로 이동한다.
    if (searchRunId === 0) return;
    (turnRef.current ?? resultsRef.current)?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [searchRunId]);
  const [scrolled, setScrolled] = useState(false);

  // 화면 전환을 브라우저 히스토리에 연결해 뒤로가기/앞으로가기가 동작하게 한다.
  const screenRef = useRef<Screen>(screen);
  const scrollByScreen = useRef<Partial<Record<Screen, number>>>({});
  screenRef.current = screen;

  useEffect(() => {
    if ("scrollRestoration" in window.history) window.history.scrollRestoration = "manual";
    window.history.replaceState({ screen: screenRef.current }, "");

    function handlePopState(event: PopStateEvent) {
      const target = (event.state as { screen?: Screen } | null)?.screen ?? "search";
      scrollByScreen.current[screenRef.current] = window.scrollY;
      setScreen(target);
    }

    window.addEventListener("popstate", handlePopState);
    return () => window.removeEventListener("popstate", handlePopState);
  }, []);

  useEffect(() => {
    const state = window.history.state as { screen?: Screen } | null;
    if (state?.screen !== screen) window.history.pushState({ screen }, "");
    const savedScroll = scrollByScreen.current[screen] ?? 0;
    window.requestAnimationFrame(() => window.scrollTo(0, savedScroll));
  }, [screen]);

  useEffect(() => {
    function handleScroll() {
      setScrolled(window.scrollY > 20);
    }
    handleScroll();
    window.addEventListener("scroll", handleScroll, { passive: true });
    return () => window.removeEventListener("scroll", handleScroll);
  }, []);

  useEffect(() => {
    const timer = window.setInterval(() => setNow(new Date()), 1000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    if (!menuOpen) return;

    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") setMenuOpen(false);
    }

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [menuOpen]);

  useEffect(() => {
    let ignore = false;
    let retryTimer: number | undefined;
    let attempt = 0;

    async function loadChunks() {
      setRecordingsLoading(true);
      setRecordingsFailed(false);
      if (attempt === 0) setRecordingsNotice("");

      try {
        const response = await fetch("/api/recordings/chunks");

        // Cloud Run이 콜드 스타트 중이면 인스턴스가 뜰 때까지(약 30초) 429/503을 돌려준다.
        if (!response.ok) throw new Error(`API ${response.status}`);

        const payload = (await response.json()) as ApiChunksResult;
        const nextRecordings = mapApiChunks(payload);

        if (!ignore) {
          setS3Recordings(nextRecordings);
          const latestDate = nextRecordings
            .map((recording) => recording.recordingDate)
            .filter(Boolean)
            .sort()
            .at(-1);

          if (latestDate) {
            const parts = dateParts(latestDate);
            if (parts) {
              setSelectedYear(parts.year);
              setSelectedMonth(parts.month);
              setSelectedDay(parts.day);
            }
          }

          setRecordingsNotice(
            nextRecordings.length > 0
              ? `GCS 청크 ${nextRecordings.length}개를 불러왔습니다.`
              : "GCS chunks/ 경로에 표시할 청크 영상이 없습니다.",
          );
          setRecordingsLoading(false);
        }
      } catch {
        if (ignore) return;

        if (attempt < CHUNK_RETRY_DELAYS_MS.length) {
          setRecordingsNotice("서버를 준비하는 중입니다. 잠시 후 녹화 영상을 다시 불러옵니다.");
          retryTimer = window.setTimeout(loadChunks, CHUNK_RETRY_DELAYS_MS[attempt]);
          attempt += 1;
          return;
        }

        setS3Recordings([]);
        setRecordingsFailed(true);
        setRecordingsNotice("녹화 영상 목록을 불러오지 못했습니다.");
        setRecordingsLoading(false);
      }
    }

    loadChunks();

    return () => {
      ignore = true;
      if (retryTimer !== undefined) {
        window.clearTimeout(retryTimer);
      }
    };
  }, [recordingsRefreshToken]);

  // 서버는 청크 길이를 모두 60초로 알려주지만 영상의 마지막 청크는 더 짧을 수 있어, 영상 정보에서 실제 길이를 읽는다.
  useEffect(() => {
    let ignore = false;

    async function measureLastChunks() {
      const lastChunks = groupRecordingsByVideo(s3Recordings).map((group) => group.chunks[group.chunks.length - 1]);

      // 브라우저의 동시 연결 수를 넘지 않게 나눠서 읽는다.
      for (let index = 0; index < lastChunks.length && !ignore; index += 4) {
        const measured = await Promise.all(lastChunks.slice(index, index + 4).map(async (chunk) => [chunk.id, await loadRecordingDuration(chunk)] as const));
        if (ignore) return;
        setMeasuredSeconds((current) => ({
          ...current,
          ...Object.fromEntries(measured.filter((entry): entry is readonly [string, number] => entry[1] !== undefined)),
        }));
      }
    }

    measureLastChunks();

    return () => {
      ignore = true;
    };
  }, [s3Recordings]);

  // 데모 녹화는 썸네일과 영상이 없어 실제 청크처럼 보이면 안 되므로 목록에는 섞지 않는다.
  const recordingItems = useMemo(
    () => s3Recordings.map((recording) => {
      const seconds = measuredSeconds[recording.id];
      return seconds === undefined ? recording : { ...recording, duration: formatDuration(seconds), durationSeconds: seconds };
    }),
    [s3Recordings, measuredSeconds],
  );
  const searchVideoOptions = useMemo(
    () => Array.from(new Set(recordingItems.map((recording) => recording.videoId)
      .filter((videoId): videoId is string => typeof videoId === "string" && showInSearchVideoOptions(videoId)))),
    [recordingItems],
  );
  const selectedDate = dateKey(selectedYear, selectedMonth, selectedDay);

  useEffect(() => {
    let ignore = false;
    let retryTimer: number | undefined;

    async function loadSuggestions() {
      setSuggestionStatus("loading");
      setSuggestionNotice("");
      setIndexedFrameCount(null);

      const params = new URLSearchParams({
        user_id: userId,
        limit: "3",
      });

      if (selectedSearchVideoId) {
        params.set("video_id", selectedSearchVideoId);
      }

      try {
        const response = await fetch(`/api/suggestions?${params.toString()}`);

        if (!response.ok) throw new Error(`API ${response.status}`);

        const payload = (await response.json()) as ApiSuggestionsResult;
        const nextSuggestions = payload.questions ?? [];
        const generatedSuggestions = nextSuggestions.filter((question) => !defaultBehaviorQuestions.has(question));

        if (!ignore) {
          setIndexedFrameCount(payload.indexed_frame_count ?? null);
          setTopQueries(payload.top_queries ?? []);

          if (payload.behavior_events?.length) {
            setBehaviorEvents((current) => {
              const merged = [...payload.behavior_events!, ...current];
              const seen = new Set<string>();
              return merged.filter((event) => {
                const key = String(event.id);
                if (seen.has(key)) return false;
                seen.add(key);
                return true;
              });
            });
          }

          if (generatedSuggestions.length) {
            setSuggestions(generatedSuggestions);
            setSuggestionSources(_suggestionSourceMap(payload.question_sources ?? [], generatedSuggestions));
            setSuggestionStatus("ready");
            setSuggestionNotice("분석된 행동 이벤트에서 추천 질문을 생성했습니다.");
          } else {
            setSuggestions([]);
            setSuggestionSources({});
            setSuggestionStatus("loading");
            setSuggestionNotice("");
            retryTimer = window.setTimeout(loadSuggestions, 5000);
          }
        }
      } catch {
        if (!ignore) {
          setSuggestions([]);
          setSuggestionSources({});
          setSuggestionStatus("fallback");
          setTopQueries([]);
          setIndexedFrameCount(null);
          setSuggestionNotice("추천 질문 API에 연결하지 못했습니다.");
        }
      }
    }

    loadSuggestions();

    return () => {
      ignore = true;
      if (retryTimer !== undefined) {
        window.clearTimeout(retryTimer);
      }
    };
  }, [s3Recordings.length, searchVideoOptions.length, selectedSearchVideoId, userId, suggestionRefreshToken]);

  useEffect(() => {
    if (previousSearchVideoId.current === selectedSearchVideoId) return;

    if (previousSearchVideoId.current) {
      setQuery("");
      setSubmitted(false);
      setHistory([]);
      setAnswer("");
      setResults([]);
      setActiveResult(null);
      setActiveScene(null);
      setActiveSuggestionSource(null);
      setApiNotice("");
    }

    previousSearchVideoId.current = selectedSearchVideoId;
  }, [selectedSearchVideoId]);

  useEffect(() => {
    let ignore = false;

    async function loadBehaviorEvents() {
      try {
        const params = new URLSearchParams({ limit: "5" });
        if (selectedSearchVideoId) {
          params.set("video_id", selectedSearchVideoId);
        }

        const response = await fetch(`/api/recordings/events?${params.toString()}`);

        if (!response.ok) throw new Error(`API ${response.status}`);

        const payload = (await response.json()) as ApiBehaviorEventsResult;
        const nextEvents = payload.events ?? [];

        if (!ignore) {
          setBehaviorEvents(nextEvents.length > 0 ? nextEvents : []);
        }
      } catch {
        if (!ignore) {
          setBehaviorEvents([]);
        }
      }
    }

    loadBehaviorEvents();

    return () => {
      ignore = true;
    };
  }, [s3Recordings, selectedSearchVideoId, behaviorRefreshToken]);

  const filteredRecordings = useMemo(
    () => recordingItems.filter((recording) => {
      const ignoreDate = screen === "search" && searchAllDates;
      const matchesDate = ignoreDate || recording.recordingDate === selectedDate
        || (screen === "recordings" && !recording.recordingDate);
      const matchesTime = timeFilter === "all" || recording.period === timeFilter;
      return matchesDate && matchesTime;
    }),
    [recordingItems, selectedDate, timeFilter, screen, searchAllDates],
  );
  const videoGroups = useMemo(() => groupRecordingsByVideo(filteredRecordings), [filteredRecordings]);
  // 홈 타일에 "N개 구간"을 보여주기 위해 영상별 청크 수를 센다.
  const chunkCountByVideo = useMemo(() => {
    const counts = new Map<string, number>();
    videoGroups.forEach((group) => counts.set(group.videoId ?? "", group.chunks.length));
    return counts;
  }, [videoGroups]);

  // 홈의 "최근 녹화 영상": 촬영 시각이 있으면 최신순, 없으면 원래 순서를 유지해 4개만 보여준다.
  const recentRecordings = useMemo(
    () => [...filteredRecordings].sort((a, b) => (b.recordedAt ?? "").localeCompare(a.recordedAt ?? "")).slice(0, 4),
    [filteredRecordings],
  );

  const highlightedBehaviors = useMemo(
    // 같은 영상의 같은 행동은 시간 간격에 관계없이 대표 하이라이트 하나만 남긴다.
    () => selectHighlights(groupEventsForDisplay(behaviorEvents, recordingItems)
      .map((group) => group.representative)
      .map((event) => ({
        event,
        recording: recordingItems.find((recording) => eventMatchesRecording(event, recording)),
      }))
      .filter((item): item is { event: BehaviorEvent; recording: Recording } => Boolean(item.recording))
    , 5),
    [behaviorEvents, recordingItems],
  );

  const activeRecordingEvents = useMemo(
    () => eventsForRecording(activeRecording, behaviorEvents),
    [activeRecording, behaviorEvents],
  );
  const activeVideoEvents = useMemo(
    () => eventsForVideo(activeRecording.videoId, behaviorEvents),
    [activeRecording.videoId, behaviorEvents],
  );

  const liveDetectionItems = highlightedBehaviors.slice(0, 4);

  // 가장 눈에 띄는 감지가 있으면 그 녹화를, 없으면 가장 최근 녹화를 보여준다.
  const latestRecording = useMemo(
    () => [...s3Recordings].sort((a, b) => {
      const aTime = a.recordedAt || `${a.recordingDate || ""}T${a.time}`;
      const bTime = b.recordedAt || `${b.recordingDate || ""}T${b.time}`;
      return bTime.localeCompare(aTime);
    })[0],
    [s3Recordings],
  );
  const liveRecording = liveDetectionItems[0]?.recording ?? latestRecording;
  const liveEvent = liveDetectionItems[0]?.event
    ?? (liveRecording ? eventsForRecording(liveRecording, behaviorEvents)[0] : undefined);

  const visibleResults = results;
  const isIncident = visibleResults[0]?.matchLevel === "incident_candidate";
  const isRecommendation = visibleResults[0]?.matchLevel === "recommended_scene";
  const playbackResult = activeScene ?? activeResult;
  const currentVideoRecordings = recordingItems
    .filter((recording) => recording.videoId && activeRecording.videoId
      ? recording.videoId === activeRecording.videoId
      : true)
    .sort((a, b) => (a.startSeconds ?? 0) - (b.startSeconds ?? 0));

  const topTitle = {
    live: ["최근 감지", `${petName}의 최근 녹화에서 분석된 행동을 확인하세요`],
    recordings: ["녹화 영상", "업로드된 영상을 둘러보세요"],
    search: ["AI 검색", "자연어로 물어보면 관련 장면을 찾아드려요"],
    chunkPlayback: ["녹화 영상 재생", "GCS 청크를 원본 흐름대로 확인합니다"],
    searchPlayback: ["검색 결과 재생", "AI가 찾은 장면과 근거를 검토합니다"],
    profile: ["마이페이지", "사용자와 알림 설정을 관리합니다"],
  }[screen];

  function go(nextScreen: Screen) {
    if (nextScreen === "profile") {
      setProfileUserNameDraft(userName);
      setProfilePetNameDraft(petName);
      setProfileNotificationDraft(notificationBehavior);
      setProfileNotice("");
    }

    scrollByScreen.current[screen] = window.scrollY;
    setScreen(nextScreen);
    setMenuOpen(false);
  }

  function openResult(result: SearchResult) {
    selectResult(result);
    scrollByScreen.current[screen] = window.scrollY;
    delete scrollByScreen.current.searchPlayback;
    setScreen("searchPlayback");
  }

  /** 결과 페이지의 고정 플레이어를 전체 화면 재생 페이지로 키운다. 선택된 장면은 그대로 유지한다. */
  function expandPlayer() {
    scrollByScreen.current[screen] = window.scrollY;
    delete scrollByScreen.current.searchPlayback;
    setScreen("searchPlayback");
  }

  /** 처음 검색은 장면을 10개까지만 가져온다. 더 있을 수 있으면 같은 질문을 이 영상으로 한정해 다시 받는다. */
  async function loadMoreScenes() {
    const base = activeResult;
    const last = lastSearchRef.current;
    if (!base?.videoId || !last || loadingMoreScenes) return;
    setLoadingMoreScenes(true);
    try {
      const response = await fetch("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: last.query,
          video_id: base.videoId,
          recording_date: searchAllDates ? undefined : dateKey(selectedYear, selectedMonth, selectedDay),
          top_k: MORE_SCENES_TOP_K,
          user_id: userId,
          time_range: { start_hour: searchStartHour, end_hour: searchEndHour },
        }),
      });
      if (!response.ok) throw new Error(`API ${response.status}`);
      const payload: ApiQueryResult = await response.json();
      const [fresh] = await clampResultsToMediaDuration(mapApiResults(payload, recordingItems), recordingItems);
      const scenes = fresh?.relatedScenes ?? [];
      // 더 받지 못했으면 기존 목록을 그대로 두고 버튼만 닫는다.
      const updated: SearchResult = {
        ...base,
        relatedScenes: scenes.length > (base.relatedScenes?.length ?? 0) ? scenes : base.relatedScenes,
        matchedSceneCount: Math.max(scenes.length, base.matchedSceneCount ?? 0),
        scenesExpanded: true,
      };
      setActiveResult(updated);
      setResults((current) => current.map((item) => (item.id === base.id ? updated : item)));
    } catch (error) {
      setApiNotice("장면을 더 불러오지 못했어요. 잠시 후 다시 시도해 주세요.");
    } finally {
      setLoadingMoreScenes(false);
    }
  }

  function selectResult(result: SearchResult) {
    setActiveResult(result);
    setPlaybackRevision((revision) => revision + 1);
    setActiveScene(result.relatedScenes?.[0] ?? result);
  }

  function openRecording(recording: Recording, event?: BehaviorEvent) {
    const playbackStartSeconds = event
      ? Math.max(0, (event.start_time ?? 0) - (recording.startSeconds ?? 0))
      : undefined;

    setActiveRecording({
      ...recording,
      playbackStartSeconds,
    });
    scrollByScreen.current[screen] = window.scrollY;
    delete scrollByScreen.current.chunkPlayback;
    setScreen("chunkPlayback");
  }

  function askFollowup(item: Followup) {
    void runSearch(item.query, null, item.video_id, item);
  }

  async function runSearch(searchText: string, sourceOverride?: SuggestedQuestion | null, chosenVideo?: string, followup?: Followup) {
    const nextQuery = searchText.trim();
    if (!nextQuery) return;
    const sourceForQuery = sourceOverride !== undefined
      ? sourceOverride
      : suggestionSources[nextQuery] === activeSuggestionSource ? activeSuggestionSource : null;

    // 장면 더 보기에서 같은 질문을 다시 보내려고 기억한다. 특정 이벤트에 묶인 질문은 더 보기를 쓰지 않는다.
    lastSearchRef.current = { query: nextQuery, pinned: sourceForQuery?.source_event_id != null };

    // 이전 질문이 끝나 있으면 대화 기록으로 넘기고 새 질문을 이어서 쌓는다.
    const previousVideos = new Set(results.map(r => r.videoId).filter(Boolean));
    const previousVideo = previousVideos.size === 1 ? results[0]?.videoId : undefined;
    setVideoChoices(null);
    if (submitted && !loading && submittedQuery && (answer || results.length > 0)) {
      setHistory((turns) => [
        ...turns.slice(-19),
        { id: Date.now(), query: submittedQuery, videoChoices, followups, answer, type: resultQueryType, timeline: resultSequenceIntent === "timeline", aggregate: aggregateResult, excluded: excludedEventCount, results },
      ]);
    }

    setQuery(""); // 대화처럼 다음 질문을 바로 입력할 수 있게 비운다
    setFollowups([]);
    setSubmittedQuery(chosenVideo ? videoTitle(chosenVideo) + " · " + nextQuery : nextQuery);
    setSubmitted(true);
    setSearchRunId((id) => id + 1);
    setLoading(true);
    setApiNotice("");
    setAnswer("");
    setClarification(null);
    setClarificationDraft("");
    setResults([]);
    setActiveResult(null);
    setActiveScene(null);
    setActiveSuggestionSource(null);

    try {
      const request = async (videoId?: string): Promise<ApiQueryResult> => {
        const response = await fetch("/api/query", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            query: nextQuery,
            video_id: videoId || undefined,
            recording_date: followup ? followup.recording_date : searchAllDates ? undefined : dateKey(selectedYear, selectedMonth, selectedDay),
            top_k: FIRST_SCENES_TOP_K,
            user_id: userId,
            source_event_id: followup?.source_event_id ?? sourceForQuery?.source_event_id ?? undefined,
            event_start: sourceForQuery?.event_start ?? undefined,
            event_end: sourceForQuery?.event_end ?? undefined,
            time_range: followup ? followup.time_range : {
              start_hour: searchStartHour,
              end_hour: searchEndHour,
            },
          }),
        });

        if (!response.ok) throw new Error(`API ${response.status}`);

        return response.json();
      };
      const genericFollowup = /^(처음|마지막|맨 처음|첫 번째)(에|에는|엔|으로)?\s*(뭐|무엇|행동|장면)/.test(nextQuery);
      const scope = chosenVideo || selectedSearchVideoId || (genericFollowup ? previousVideo : undefined);
      let payload = await request(scope);
      if (!scope && payload.video_candidates) {
        const choices = payload.video_candidates;
        const inferred = previousVideo && choices.includes(previousVideo)
          ? previousVideo : choices.length === 1 ? choices[0] : undefined;
        if (inferred) {
          payload = await request(inferred);
        } else {
          setVideoChoices(choices.length ? choices : searchVideoOptions);
          setResultQueryType("search");
          setAnswer(payload.answer || "어느 영상에서 이어서 볼까요?");
          return;
        }
      }
      const mappedResults = mapApiResults(payload, recordingItems);
      const aggregate = payload.aggregate_result ?? null;
      // 시퀀스와 집계는 점수로 걸러내지 않고 근거 구간을 전부 보여준다.
      const rankedResults = (payload.query_type && payload.query_type !== "search") || aggregate ? mappedResults : pickRelevantResults(mappedResults);
      const nextResults = await clampResultsToMediaDuration(rankedResults, recordingItems);
      setAnswer(nameVideosInAnswer(payload.answer || `${nextQuery}와 관련된 장면을 찾았어요.`, nextResults));
      if (!scope && payload.query_type === "state" && nextResults.length) {
        setVideoChoices([...new Set(nextResults.flatMap(r => r.videoId ? [r.videoId] : []))]);
      }
      setFollowups(payload.followups ?? []);
      setClarification(payload.clarification ?? null);
      setResultQueryType(payload.query_type === "sequence" ? "sequence" : aggregate ? "aggregate" : "search");
      setAggregateResult(aggregate);
      setExcludedEventCount(payload.excluded_event_count ?? 0);
      setResultSequenceIntent(payload.sequence_intent ?? "timeline");
      setResults(nextResults);
      if (nextResults[0]) selectResult(nextResults[0]);

      if (payload.behavior_events?.length) {
        setBehaviorEvents((current) => {
          const merged = [...payload.behavior_events!, ...current];
          const seen = new Set<string>();
          return merged.filter((event) => {
            const key = String(event.id);
            if (seen.has(key)) return false;
            seen.add(key);
            return true;
          });
        });
      }
    } catch (error) {
      console.error("검색 결과 처리 실패", error);
      setAnswer(`"${nextQuery}" 검색 중 문제가 발생했습니다. 백엔드와 인덱스 상태를 확인해주세요.`);
      setClarification(null);
      setAggregateResult(null);
      setResults([]);
      setActiveResult(null);
      setActiveScene(null);
      setApiNotice("FastAPI 서버 또는 검색 인덱스에 연결하지 못했습니다.");
    } finally {
      setLoading(false);
    }
  }

  async function submitSearch(event?: FormEvent) {
    event?.preventDefault();
    await runSearch(query);
  }

  // 결과 목록 옆에 고정 플레이어를 둘 수 있는 상태인지
  const showInlinePlayer = !loading && submitted && Boolean(playbackResult) && visibleResults.length > 0;
  const timeFilterActive = !(searchStartHour === 0 && searchEndHour === 24);
  const appliedFilterCount = (searchAllDates ? 0 : 1) + (selectedSearchVideoId ? 1 : 0) + (timeFilterActive ? 1 : 0);

  function newConversation() {
    setVideoChoices(null);
    setHistory([]);
    setQuery("");
    setSubmitted(false);
    setAnswer("");
    setClarification(null);
    setClarificationDraft("");
    setResults([]);
    setActiveResult(null);
    setActiveScene(null);
    setActiveSuggestionSource(null);
    setApiNotice("");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function applySuggestion(text: string) {
    // 대화 중에는 추천 칩을 누르면 바로 이어서 질문한다.
    if (submitted) {
      const source = suggestionSources[text] ?? null;
      setActiveSuggestionSource(source);
      void runSearch(text, source);
      return;
    }
    setQuery(text);
    setActiveSuggestionSource(suggestionSources[text] ?? null);
    setSubmitted(false);
    setAnswer("");
    setClarification(null);
    setClarificationDraft("");
    setResults([]);
    setActiveResult(null);
    setActiveScene(null);
    setApiNotice("");
  }

  async function reindexLocalFrames() {
    setReindexing(true);
    setRecordingsNotice("로컬 프레임 인덱스를 갱신하는 중입니다.");
    setSuggestions([]);
    setSuggestionSources({});
    setSuggestionStatus("loading");
    setSuggestionNotice("");

    const params = new URLSearchParams();
    if (selectedSearchVideoId) {
      params.set("video_id", selectedSearchVideoId);
    }

    try {
      const response = await fetch(`/api/frames/reindex${params.toString() ? `?${params.toString()}` : ""}`, {
        method: "POST",
      });

      if (!response.ok) throw new Error(`API ${response.status}`);

      setRecordingsNotice("로컬 프레임 인덱스 갱신이 완료되었습니다.");
      setBehaviorRefreshToken((value) => value + 1);
      setSuggestionRefreshToken((value) => value + 1);
    } catch {
      setRecordingsNotice("로컬 프레임 인덱스 갱신에 실패했습니다. 프레임 폴더와 백엔드를 확인해주세요.");
    } finally {
      setReindexing(false);
    }
  }

  async function removeTopQuery(queryToRemove: string) {
    const previousQueries = topQueries;
    setTopQueries((items) => items.filter((item) => item.query !== queryToRemove));

    try {
      const response = await fetch(`/api/users/${encodeURIComponent(userId)}/frequent-queries`, {
        method: "DELETE",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: queryToRemove }),
      });

      if (!response.ok) throw new Error(`API ${response.status}`);
    } catch {
      setTopQueries(previousQueries);
      setSuggestionNotice("자주 찾는 검색어를 삭제하지 못했습니다.");
    }
  }

  function startPetNameEdit() {
    setAvatarPickerOpen(false);
    setPetNameDraft(petName);
    setEditingPetName(true);
  }

  function savePetName() {
    const nextName = petNameDraft.trim() || defaultPetName;
    setPetName(nextName);
    window.localStorage.setItem("kidogkidog_pet_name", nextName);
    setEditingPetName(false);
  }

  function saveProfile() {
    const nextUserName = profileUserNameDraft.trim() || defaultUserName;
    const nextPetName = profilePetNameDraft.trim() || defaultPetName;

    setUserName(nextUserName);
    setPetName(nextPetName);
    setPetNameDraft(nextPetName);
    setNotificationBehavior(profileNotificationDraft);
    setHasUnreadNotification(true);

    window.localStorage.setItem("kidogkidog_user_name", nextUserName);
    window.localStorage.setItem("kidogkidog_pet_name", nextPetName);
    window.localStorage.setItem("kidogkidog_notification_behavior", profileNotificationDraft);

    setProfileUserNameDraft(nextUserName);
    setProfilePetNameDraft(nextPetName);
    setProfileNotice("저장되었습니다.");
  }

  function cancelPetNameEdit() {
    setPetNameDraft(petName);
    setEditingPetName(false);
  }

  function selectPetAvatar(nextAvatar: string) {
    setPetAvatar(nextAvatar);
    window.localStorage.setItem("kidogkidog_pet_avatar", nextAvatar);
    setAvatarPickerOpen(false);
  }

  function stepResult(delta: number) {
    if (!activeResult || visibleResults.length === 0) return;

    const index = Math.max(0, visibleResults.findIndex((item) => item.id === activeResult.id));
    const nextIndex = Math.min(visibleResults.length - 1, Math.max(0, index + delta));
    selectResult(visibleResults[nextIndex]);
  }

  function stepRecording(delta: number) {
    const source = currentVideoRecordings.length > 0 ? currentVideoRecordings : recordingItems;
    if (source.length === 0) return;
    const index = Math.max(0, source.findIndex((item) => item.id === activeRecording.id));
    const nextIndex = Math.min(source.length - 1, Math.max(0, index + delta));
    setActiveRecording(source[nextIndex]);
  }

  return (
    <div className="app-shell" data-theme={theme} data-screen={screen}>
      {menuOpen && <div className="sidebar-backdrop" onClick={() => setMenuOpen(false)} />}
      <aside className={menuOpen ? "sidebar open" : "sidebar"}>
        <div className="brand">
          <div className="brand-mark">
            <PawMark />
          </div>
          <div>
            <strong>kidog<span>kidog</span></strong>
            <p>AI 펫캠 검색</p>
          </div>
          <button className="sidebar-close" type="button" onClick={() => setMenuOpen(false)} aria-label="메뉴 닫기">
            <Icon>close</Icon>
          </button>
        </div>

        <p className="nav-label">메뉴</p>
        {[
          { key: "live" as const, icon: "history", label: "최근 감지" },
          { key: "recordings" as const, icon: "grid_view", label: "녹화 영상" },
          { key: "search" as const, icon: "search", label: "AI 검색" },
        ].map((item) => {
          const activeScreen = screen === "chunkPlayback" ? "recordings" : screen === "searchPlayback" ? "search" : screen;
          const active = activeScreen === item.key;
          return (
            <button className={active ? "nav-item active" : "nav-item"} key={item.key} onClick={() => go(item.key)}>
              <Icon filled={active}>{item.icon}</Icon>
              {item.label}
            </button>
          );
        })}

        <div className={editingPetName ? "pet-status editing" : "pet-status"} onClick={() => {
          if (!editingPetName) startPetNameEdit();
        }}>
          <div className="pet-avatar-wrap" onClick={(event) => event.stopPropagation()}>
            <button
              className={avatarPickerOpen ? "pet-avatar active" : "pet-avatar"}
              type="button"
              aria-label="펫 아이콘 변경"
              onClick={() => setAvatarPickerOpen((open) => !open)}
            >
              {petAvatar}
            </button>
            {avatarPickerOpen && (
              <div className="pet-avatar-picker">
                {petAvatarOptions.map((avatar) => (
                  <button
                    className={avatar === petAvatar ? "active" : ""}
                    type="button"
                    key={avatar}
                    onClick={() => selectPetAvatar(avatar)}
                    aria-label={`${avatar} 선택`}
                  >
                    {avatar}
                  </button>
                ))}
              </div>
            )}
          </div>
          {editingPetName ? (
            <div className="pet-edit" onClick={(event) => event.stopPropagation()}>
              <input
                value={petNameDraft}
                autoFocus
                maxLength={12}
                onChange={(event) => setPetNameDraft(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter") savePetName();
                  if (event.key === "Escape") cancelPetNameEdit();
                }}
              />
              <div className="pet-edit-actions">
                <button type="button" onClick={savePetName} aria-label="이름 저장"><Icon>check</Icon></button>
                <button type="button" onClick={cancelPetNameEdit} aria-label="이름 수정 취소"><Icon>close</Icon></button>
              </div>
            </div>
          ) : (
            <>
              <div className="pet-info">
                <div className="pet-name-row">
                  <strong>{petName}</strong>
                  <button className="pet-edit-button" type="button" aria-label="펫 이름 수정">
                    <Icon>edit</Icon>
                  </button>
                </div>
                <p>거실 카메라 · 온라인 <span className="status-dot" /></p>
              </div>
            </>
          )}
        </div>
      </aside>

      <main className="main">
        <header className={scrolled ? "topbar scrolled" : "topbar"}>
          <button className="topbar-menu" type="button" onClick={() => setMenuOpen(true)} aria-label="메뉴 열기" aria-expanded={menuOpen}>
            <Icon>menu</Icon>
          </button>
          <div className="topbar-brand" onClick={() => go("search")}>
            <div className="brand-mark">
              <PawMark />
            </div>
            <strong className="topbar-logo-text">KIDOG<span>KIDOG</span></strong>
          </div>

          <nav className="topbar-nav">
            {[
              { key: "search" as const, label: "AI 검색" },
              { key: "recordings" as const, label: "녹화 영상" },
              { key: "live" as const, label: "최근 감지" },
            ].map((item) => {
              const activeScreen = screen === "chunkPlayback" ? "recordings" : screen === "searchPlayback" ? "search" : screen;
              const active = activeScreen === item.key;
              return (
                <button
                  key={item.key}
                  className={active ? "topbar-nav-item active" : "topbar-nav-item"}
                  type="button"
                  onClick={() => go(item.key)}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          <div className="top-actions">
            <button className="icon-button" onClick={() => setTheme(theme === "dark" ? "light" : "dark")} aria-label="테마 전환">
              <Icon>{theme === "dark" ? "light_mode" : "dark_mode"}</Icon>
            </button>
            <div className="notification-wrap">
              <button className="icon-button" onClick={() => {
                setNotificationOpen((open) => !open);
                setHasUnreadNotification(false);
              }} aria-label="알림">
                <Icon>notifications</Icon>
                {hasUnreadNotification && <span className="notification-dot" />}
              </button>
              {notificationOpen && (
                <div className="notification-popover">
                  <div className="notification-popover-head">
                    <strong>알림</strong>
                    <button type="button" onClick={() => setNotificationOpen(false)} aria-label="알림 닫기">
                      <Icon>close</Icon>
                    </button>
                  </div>
                  <p>
                    {notificationBehavior.trim()
                      ? `알림 조건: ${notificationBehavior}`
                      : "마이페이지에서 알림받고 싶은 내용을 입력하세요!"}
                  </p>
                </div>
              )}
            </div>
            <button className="user-avatar" type="button" onClick={() => go("profile")} aria-label="마이페이지">
              {Array.from(userName.trim() || defaultUserName)[0]}
            </button>
          </div>
        </header>

        <div className="content">
          {screen === "live" && (
            <section className="live-grid">
              <header className="home2-pagehead">
                <span className="home2-script">{petName === "코코" ? "Coco's moments" : "Latest moments"}</span>
                <h1>최근 감지</h1>
                <p>{petName}의 최근 녹화에서 분석된 행동을 확인하세요</p>
              </header>
              <div className="stack">
                <VideoPanel
                  label="최근 녹화"
                  camera=""
                  time={liveRecording ? (liveRecording.recordedAt ? `${liveRecording.recordingDate ?? ""} ${liveRecording.time}`.trim() : `영상 시작 후 ${liveRecording.time}`) : ""}
                  videoUrl={liveRecording?.videoUrl}
                  showControls={false}
                  loop
                />
                <div className="metric-row">
                  <Metric icon="pets" label="가장 최근 감지" value={liveEvent?.summary || "분석된 행동 기록이 아직 없어요"} />
                  <Metric icon="schedule" label="수신 영상" value={`${s3Recordings.length || recordingItems.length}개 청크${liveRecording?.videoId ? ` · ${videoTitle(liveRecording.videoId)}` : ""}`} />
                </div>
              </div>
              <aside className="side-panel">
                <div className="panel-title">
                  <Icon filled>auto_awesome</Icon>
                  <strong>최근 감지</strong>
                </div>
                <div className="moment-card">
                  <span>가장 최근 감지</span>
                  <strong>{liveEvent?.summary || "아직 분석된 감지 기록이 없어요"}</strong>
                  {liveEvent && (
                    <div className="tag-row">
                      {liveRecording && tagList(liveRecording.tags)}
                      <span className="confidence">{scoreBehavior(liveEvent)}%</span>
                    </div>
                  )}
                </div>
                <p className="section-kicker">최근 감지 기록</p>
                <div className="event-list">
                  {liveDetectionItems.length === 0 && (
                    <p className="empty-note">분석이 끝난 영상이 올라오면 여기에 행동 기록이 표시돼요.</p>
                  )}
                  {liveDetectionItems.map((item) => (
                    <button className="event-item live-event-button" key={`${item.event.id}-${item.recording.id}`} onClick={() => openRecording(item.recording, item.event)}>
                      <div className="event-icon"><Icon filled>auto_awesome</Icon></div>
                      <div>
                        <strong>{behaviorTitle(item.event)}</strong>
                        <p>{item.event.summary || `${petName}의 행동 변화가 감지된 구간입니다.`}</p>
                        <span>{behaviorTimeLabel(item.event, item.recording)} · {scoreBehavior(item.event)}%</span>
                      </div>
                    </button>
                  ))}
                </div>
                <button className="primary-button" onClick={() => go("search")}>
                  <Icon>search</Icon>
                  지난 영상에서 장면 검색하기
                </button>
              </aside>
            </section>
          )}

          {screen === "recordings" && (
            <section className="recording-page stack">
              <header className="home2-pagehead">
                <span className="home2-script">{petName === "코코" ? "Coco's archive" : "Archive"}</span>
                <h1>녹화 영상</h1>
                <p>{searchAllDates ? "" : ""}{selectedYear}년 {selectedMonth}월 {selectedDay}일</p>
              </header>
              <DateFilter selectedYear={selectedYear} setSelectedYear={setSelectedYear} selectedMonth={selectedMonth} setSelectedMonth={setSelectedMonth} selectedDay={selectedDay} setSelectedDay={setSelectedDay} />
              <TimeChips value={timeFilter} onChange={setTimeFilter} />
              <BehaviorHighlights
                items={highlightedBehaviors}
                petName={petName}
                onOpen={(recording) => openRecording(recording)}
              />
              <div className="clip-grid">
                {videoGroups.map((group) => (
                  <VideoCard key={group.id} group={group} eventCount={group.chunks.reduce((sum, clip) => sum + eventsForRecording(clip, behaviorEvents).length, 0)} onOpen={() => openRecording(group.chunks[0])} />
                ))}
              </div>
              {filteredRecordings.length === 0 && (
                <RecordingsStatus loading={recordingsLoading} failed={recordingsFailed} notice={recordingsNotice} onRetry={() => setRecordingsRefreshToken((token) => token + 1)} />
              )}
            </section>
          )}

          {screen === "search" && (
            <section className="search-page">
              <div className={submitted ? "search-hero compact" : "search-hero"}>
                <div className="search-hero-texture" aria-hidden="true" />
                <div className="search-hero-glow glow-a" aria-hidden="true" />
                <div className="search-hero-glow glow-b" aria-hidden="true" />
                <div className="search-hero-glow glow-c" aria-hidden="true" />
                <PawMark className="search-hero-mascot" />
                <img className="home2-mascot" src="/home2/mascot-esrgan.jpg" alt="꼬리를 흔들며 인사하는 KIDOGKIDOG 마스코트 로봇 강아지" />
                <div className="home2-hero-fade" aria-hidden="true" />
                <div className="home2-hello" aria-hidden="true">{petName === "코코" ? "hello, coco" : "hello"}</div>
                <div className="search-hero-inner">
                  {submitted && (
                    <button type="button" className="home2-new-search" onClick={newConversation}>＋ 새 검색</button>
                  )}
                  <div className="search-heading">
                    <Icon filled>auto_awesome</Icon>
                    <strong>AI 영상 검색</strong>
                  </div>
                  <h2>{petName}의 하루 중<br />무엇이 궁금하세요?</h2>
                  <p className="home2-lead">"{petName}가 밥 먹는 장면"처럼 입력하면 AI가 하루 영상에서 관련 구간을 찾아드려요.</p>
                  <div className="search-bar-wrap">
                    <div className="search-bar-glow" aria-hidden="true" />
                    <form className="search-bar" onSubmit={submitSearch}>
                      <Icon>search</Icon>
                      <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder={submitted ? "이어서 물어보세요" : "예: 강아지가 밥 먹는 장면 찾아줘"} />
                      <button className={loading ? "loading" : ""} type="submit" disabled={loading}>
                        {loading && <span className="button-spinner" />}
                        <span className="search-submit-label">{loading ? "검색 중" : "검색"}</span>
                        {!loading && <span className="search-submit-icon" aria-hidden="true"><Icon>search</Icon></span>}
                      </button>
                    </form>
                  </div>
                  <div className={filtersOpen ? "filter-wrap open" : "filter-wrap"}>
                    <button
                      type="button"
                      className="filter-summary"
                      aria-expanded={filtersOpen}
                      aria-controls="search-filters"
                      onClick={() => setFiltersOpen((open) => !open)}
                    >
                      <Icon>tune</Icon>
                      <span className="filter-summary-label">검색 범위</span>
                      <span className="filter-summary-values">
                        <em className={searchAllDates ? "" : "active"}>{searchAllDates ? "전체 날짜" : `${selectedMonth}월 ${selectedDay}일`}</em>
                        <i>·</i>
                        <em className={selectedSearchVideoId ? "active" : ""}>{selectedSearchVideoId ? videoTitle(selectedSearchVideoId) : "전체 영상"}</em>
                        <i>·</i>
                        <em className={timeFilterActive ? "active" : ""}>{formatHourRange(searchStartHour, searchEndHour)}</em>
                      </span>
                      {appliedFilterCount > 0 && <span className="filter-badge">{appliedFilterCount}</span>}
                      <span className="filter-summary-toggle">
                        {filtersOpen ? "접기" : "필터 펼치기"}
                        <Icon>expand_more</Icon>
                      </span>
                    </button>
                    <div className="filter-panel" id="search-filters">
                      <div className="filter-panel-inner">
                        <div className="search-filters" role="group" aria-label="검색 범위">
                          <div className="filter-item">
                            <span className="filter-label"><Icon>calendar_today</Icon>날짜</span>
                            <div className="date-scope">
                              <div className="seg-toggle" role="radiogroup" aria-label="날짜 범위">
                                <button type="button" role="radio" aria-checked={searchAllDates} className={searchAllDates ? "on" : ""} onClick={() => setSearchAllDates(true)}>
                                  전체 날짜
                                </button>
                                <button type="button" role="radio" aria-checked={!searchAllDates} className={!searchAllDates ? "on" : ""} onClick={() => setSearchAllDates(false)}>
                                  날짜 지정
                                </button>
                              </div>
                              {/* 전체 날짜일 때 날짜를 고르려고 누르면 자동으로 날짜 지정으로 바뀐다. */}
                              <div className={`date-picker-slot${searchAllDates ? " dimmed" : ""}`} onClickCapture={() => setSearchAllDates(false)}>
                                <DateFilter selectedYear={selectedYear} setSelectedYear={setSelectedYear} selectedMonth={selectedMonth} setSelectedMonth={setSelectedMonth} selectedDay={selectedDay} setSelectedDay={setSelectedDay} compact />
                              </div>
                            </div>
                          </div>
                          <div className="filter-item">
                            <span className="filter-label"><Icon>videocam</Icon>영상</span>
                            <select className="video-select" aria-label="검색할 영상" value={selectedSearchVideoId} onChange={(event) => setSelectedSearchVideoId(event.target.value)}>
                              <option value="">전체 영상</option>
                              {searchVideoOptions.map((videoId) => (
                                <option value={videoId} key={videoId}>{videoTitle(videoId)}</option>
                              ))}
                            </select>
                          </div>
                          <div className="filter-item filter-time">
                            <span className="filter-label"><Icon>schedule</Icon>시간대<b className="filter-time-value">{formatHourRange(searchStartHour, searchEndHour)}</b></span>
                            <TimeRangeBar
                              startHour={searchStartHour}
                              endHour={searchEndHour}
                              onChange={(start, end) => {
                                setSearchStartHour(start);
                                setSearchEndHour(end);
                              }}
                            />
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                  <div className="suggestions">
                    <span><Icon>auto_awesome</Icon>추천</span>
                    {selectedSearchVideoId && indexedFrameCount === 0 ? (
                      <div className="suggestion-loading suggestion-message">
                        <Icon>info</Icon>
                        <strong>이 영상의 검색용 분석이 아직 완료되지 않았어요</strong>
                      </div>
                    ) : suggestionStatus === "loading" ? (
                      <div className="suggestion-loading">
                        <span className="loading-mark"><Icon filled>auto_awesome</Icon></span>
                        <strong>추천질문 생성중입니다</strong>
                      </div>
                    ) : (
                      suggestions.map((item) => (
                        <button key={item} onClick={() => applySuggestion(item)}>{item}</button>
                      ))
                    )}
                  </div>
                  {suggestionNotice && <p className="suggestion-note">{suggestionNotice}</p>}
                  {topQueries.length > 0 && (
                    <div className="query-summary">
                      <span className="query-summary-label">자주 찾는 검색어</span>
                      {topQueries.map((item) => (
                        <span className="query-chip" key={item.query}>
                          <button className="query-chip-main" type="button" onClick={() => applySuggestion(item.query)}>
                            {item.query}
                          </button>
                          <button
                            className="query-chip-remove"
                            type="button"
                            onClick={(event) => {
                              event.stopPropagation();
                              void removeTopQuery(item.query);
                            }}
                            aria-label={`${item.query} 삭제`}
                          >
                            <Icon>close</Icon>
                          </button>
                        </span>
                      ))}
                    </div>
                  )}
                  <button
                    type="button"
                    className="search-hero-scroll-cue"
                    onClick={() => recordingsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" })}
                    aria-label="녹화 영상 목록으로 스크롤"
                  >
                    <span>녹화 영상 보기</span>
                    <Icon>keyboard_arrow_down</Icon>
                  </button>
                </div>
              </div>

              <div className="search-page-inner">
                <div ref={resultsRef} className="results-anchor" aria-hidden="true" />
                {loading ? (
                  <div className="search-results stack">
                    {history.map((turn) => (
                      <PastTurn onFollowup={loading ? undefined : askFollowup} key={turn.id} turn={turn} activeId={activeResult?.id} onOpen={selectResult}
                        onChoose={loading ? undefined : id => void runSearch(turn.query, null, id)} />
                    ))}
                    {submittedQuery && (
                      <div className="home2-userq" ref={turnRef}><span>{submittedQuery}</span></div>
                    )}
                    <div className="search-loading-card">
                      <span className="search-spinner" />
                      <strong>AI가 영상을 검색하고 있어요</strong>
                      <p>선택한 영상과 시간대에서 비슷한 장면을 찾는 중입니다.</p>
                      {slowSearch && (
                        <p className="slow-hint">서버가 쉬고 있다가 깨어나는 중이라 처음 한 번은 오래 걸릴 수 있어요. 잠시만 기다려 주세요.</p>
                      )}
                    </div>
                  </div>
                ) : submitted ? (
                  <div className="search-results stack">
                    {apiNotice && <p className="notice">{apiNotice}</p>}
                    <div className={showInlinePlayer ? "results-split" : "results-flat"}>
                    <div className="results-main stack">
                    {history.map((turn) => (
                      <PastTurn onFollowup={loading ? undefined : askFollowup} key={turn.id} turn={turn} activeId={activeResult?.id} onOpen={selectResult}
                        onChoose={loading ? undefined : id => void runSearch(turn.query, null, id)} />
                    ))}
                    {submittedQuery && (
                      <div className="home2-userq" ref={turnRef}><span>{submittedQuery}</span></div>
                    )}
                    {resultQueryType === "search" && <div className="answer-card">
                      <div className="brand-mark answer-mark"><PawMark /></div>
                      <div>
                        <span>{clarification ? "질문 확인" : "검색 답변"}</span>
                        {submittedQuery && <p className="answer-question">질문 · {submittedQuery}</p>}
                        {loading ? (
                          <p className="answer-loading">
                            <span className="loading-mark"><Icon filled>auto_awesome</Icon></span>
                            답변 생성중입니다
                          </p>
                        ) : (
                          <p>{answer}</p>
                        )}
                        <VideoChoices ids={videoChoices} onChoose={id => void runSearch(submittedQuery, null, id)} />
                        {clarification && (
                          <div className="clarification-flow" aria-label="질문 다시 확인하기">
                            {clarification.options.length > 0 && (
                              <div className="clarification-options">
                                {clarification.options.map((option) => (
                                  <button key={option.query} type="button" onClick={() => void runSearch(option.query)}>
                                    {option.label}
                                  </button>
                                ))}
                              </div>
                            )}
                            <form className="clarification-form" onSubmit={(event) => {
                              event.preventDefault();
                              void runSearch(clarificationDraft);
                            }}>
                              <input
                                aria-label="질문을 직접 고쳐 입력"
                                value={clarificationDraft}
                                onChange={(event) => setClarificationDraft(event.target.value)}
                                placeholder={clarification.options.length > 0 ? "다른 뜻이라면 질문을 적어 주세요" : "보고 싶은 행동이나 장면을 적어 주세요"}
                              />
                              <button type="submit" disabled={!clarificationDraft.trim()}>다시 질문</button>
                            </form>
                          </div>
                        )}
                      </div>
                    </div>}
                    {!loading && (resultQueryType === "sequence" || (resultQueryType === "aggregate" && aggregateResult) || visibleResults.length > 0) && (
                      <>
                        {resultQueryType === "aggregate" && aggregateResult ? (
                          <AggregatePanel
                            aggregate={aggregateResult}
                            answer={answer}
                            question={submittedQuery}
                            results={visibleResults}
                            activeId={activeResult?.id}
                            onOpen={selectResult}
                          />
                        ) : resultQueryType === "sequence" ? (
                          <SequencePanel
                            timeline={resultSequenceIntent === "timeline"}
                            answer={answer}
                            question={submittedQuery}
                            results={visibleResults}
                            activeId={activeResult?.id}
                            excludedCount={excludedEventCount}
                            onOpen={selectResult}
                          />
                        ) : (
                          <>
                            <div className="result-header">
                              <strong>{isIncident ? "사고 장면 후보" : isRecommendation ? "추천 장면" : "관련 장면"} {visibleResults.length}개</strong>
                              <span>{isIncident ? "행동 기록 기준" : isRecommendation ? "행동 기준 추천" : visibleResults.every(result => result.matchLevel === "state_scene") ? "장면별 행동" : visibleResults.some((result) => result.matchLevel === "interpretive_context") ? "답변의 근거가 된 장면" : visibleResults.some((result) => result.matchLevel === "related_event" || result.matchLevel === "related") ? "비슷한 장면 · 세부 조건 미확인" : visibleResults.some((result) => result.matchLevel === "object_label") ? "객체 감지 장면" : visibleResults.every((result) => MATCH_LABELS[result.matchLevel ?? ""]) ? "일치 장면" : "유사도 순"}</span>
                            </div>
                            <div className="result-grid">
                              {visibleResults.map((result) => (
                                <ResultCard key={result.id} result={result} active={result.id === activeResult?.id} onOpen={() => selectResult(result)} />
                              ))}
                            </div>
                          </>
                        )}
                      </>
                    )}
                    <FollowupQuestions items={followups} onAsk={askFollowup} />
                    </div>
                    {showInlinePlayer && playbackResult && activeResult && (
                      <aside className="results-player" aria-label="선택한 영상">
                        <VideoPanel
                          key={`inline-${playbackResult.id}-${playbackRevision}`}
                          label="검색 결과 구간 재생"
                          camera=""
                          time={playbackResult.displayDateTime || playbackResult.time}
                          videoUrl={playbackResult.videoUrl}
                          startAtSeconds={playbackResult.playbackStartSeconds ?? playbackResult.seekStartSeconds}
                          playbackSegments={searchPlaybackSegments(playbackResult, recordingItems)}
                        />
                        <dl className="results-player-meta">
                          <dt>영상 위치</dt>
                          <dd>{playbackResult.displayDateTime || playbackResult.time}</dd>
                          {playbackResult.playbackEndSeconds !== undefined && (
                            <>
                              <dt>영상 구간</dt>
                              <dd>{formatSeconds(playbackResult.displayStartSeconds ?? 0)} - {formatSeconds(playbackResult.displayEndSeconds ?? playbackResult.playbackEndSeconds)}</dd>
                            </>
                          )}
                          {resultQueryType === "search" && playbackResult.objects.length > 0 && (
                            <>
                              <dt>검출 객체</dt>
                              <dd className="tag-row">{tagList(playbackResult.objects)}</dd>
                            </>
                          )}
                        </dl>
                        {resultQueryType === "search" && (activeResult.relatedScenes?.length ?? 0) > 1 && (
                          <div className="results-player-related">
                            <h4>같은 영상의 관련 장면 · 누르면 해당 시점으로 이동</h4>
                            <div className="results-player-scenes">
                              {activeResult.relatedScenes!.map((scene) => (
                                <button
                                  type="button"
                                  key={scene.id}
                                  className={scene.id === playbackResult.id ? "active" : ""}
                                  onClick={() => {
                                    setActiveScene(scene);
                                    setPlaybackRevision((revision) => revision + 1);
                                  }}
                                >
                                  <div
                                    className="results-scene-thumb"
                                    style={scene.thumbnailUrl ? { backgroundImage: `url(${scene.thumbnailUrl})` } : { background: gradients[scene.thumb] }}
                                  />
                                  <span>{scene.clockTime || scene.time}</span>
                                </button>
                              ))}
                            </div>
                            {!activeResult.scenesExpanded && !lastSearchRef.current?.pinned && (
                              <button type="button" className="results-scenes-more" disabled={loadingMoreScenes} onClick={() => void loadMoreScenes()}>
                                {loadingMoreScenes ? "불러오는 중…" : "장면 더 보기"}
                              </button>
                            )}
                          </div>
                        )}
                        <button type="button" className="results-player-expand" onClick={expandPlayer}>
                          <Icon>open_in_full</Icon>크게 보기{resultQueryType === "sequence" ? " · 단계 이동" : ""}
                        </button>
                      </aside>
                    )}
                    </div>
                  </div>
                ) : (
                  <section className="home2-examples" aria-label="검색 예시">
                    <div className="home2-examples-head">
                      <span className="home2-pill">AI 영상 검색</span>
                      <h2>말하듯 물어보면<br />그 장면을 찾아드려요</h2>
                      <span className="home2-examples-sub">검색 결과 예시 · 카드를 누르면 질문으로 이어져요</span>
                    </div>
                    <div className="home2-examples-grid">
                      {[
                        { key: "action", label: "행동 검색", q: "사료 그릇에 접근한 장면이 있어?", a: "밥 먹는 장면을 영상 2개에서 찾았어요." },
                        { key: "order", label: "순서 검색", q: "오늘 뭐했어?", a: "영상에서 확인된 행동을 시간순으로 정리했어요." },
                        { key: "count", label: "횟수 검색", q: "밥 몇번 먹었어?", a: "음식을 먹는 장면이 11개 구간에서 확인됐어요." },
                      ].map((card) => (
                        <button type="button" className="home2-example lift" key={card.key} onClick={() => applySuggestion(card.q)} title={`질문하기: ${card.q}`}>
                          <span className="home2-example-label">{card.label}</span>
                          <span className="home2-bubble">{card.q}</span>
                          <span className="home2-reply">
                            <span className="home2-reply-avatar" aria-hidden="true"><img src="/home2/mascot.png" alt="" /></span>
                            <span>{card.a}</span>
                          </span>
                          {card.key === "action" && (
                            <span className="home2-shot">
                              <span className="home2-shot-img"><img src="/home2/ex-action.jpg" alt="" /><span className="home2-shot-badge">▶ 00:39</span></span>
                              <span className="home2-shot-cap">자동 급식기 앞의 반려동물 · 구간 00:11–01:07</span>
                            </span>
                          )}
                          {card.key === "order" && (
                            <span className="home2-steps">
                              {[
                                { img: "ex-order-a", t: "A · 장난감 인형 떨어뜨리기" },
                                { img: "ex-order-b", t: "B · 8자 장난감 밀기" },
                                { img: "ex-order-c", t: "C · 사람 곁에 있기" },
                              ].map((step) => (
                                <span className="home2-step" key={step.img}><img src={`/home2/${step.img}.jpg`} alt="" /><b>{step.t}</b></span>
                              ))}
                            </span>
                          )}
                          {card.key === "count" && (
                            <span className="home2-count">
                              <span className="home2-count-num"><i>11</i> 회</span>
                              <span>감지된 행동 구간 기준<br />발생 목록에서 장면 확인</span>
                            </span>
                          )}
                        </button>
                      ))}
                    </div>
                  </section>
                )}

                <BehaviorHighlights
                  items={highlightedBehaviors}
                  petName={petName}
                  onOpen={(recording) => openRecording(recording)}
                />

                <div className="home-rec" ref={recordingsRef}>
                  <div className="home-rec-top">
                    <div className="home-rec-head">
                      <h2>최근 녹화 영상</h2>
                      <p>{searchAllDates ? "전체 날짜" : `${selectedYear}년 ${selectedMonth}월 ${selectedDay}일`} · 총 {filteredRecordings.length}개 클립 · 눌러서 바로 재생</p>
                    </div>
                    <div className="home-rec-filter">
                      <TimeChips value={timeFilter} onChange={setTimeFilter} compact />
                    </div>
                  </div>
                  <div className="home-rec-grid">
                    {recentRecordings.map((clip) => (
                      <HomeClipTile key={clip.id} clip={clip} eventCount={eventsForRecording(clip, behaviorEvents).length} chunkCount={chunkCountByVideo.get(clip.videoId ?? "") ?? 1} onOpen={() => openRecording(clip)} />
                    ))}
                  </div>
                  {filteredRecordings.length === 0 && (
                    <RecordingsStatus loading={recordingsLoading} failed={recordingsFailed} notice={recordingsNotice} onRetry={() => setRecordingsRefreshToken((token) => token + 1)} />
                  )}
                  {filteredRecordings.length > recentRecordings.length && (
                    <div className="home-rec-more">
                      <button className="secondary-button" type="button" onClick={() => go("recordings")}>
                        녹화 영상 전체 보기<Icon>arrow_forward</Icon>
                      </button>
                    </div>
                  )}
                </div>

                <div className="brand-callout-banner">
                  <span className="home2-foot-avatar" aria-hidden="true"><img src="/home2/mascot.png" alt="" /></span>
                  <div className="brand-callout-content">
                    <span className="brand-callout-kicker">KIDOGKIDOG PET AI PLATFORM</span>
                    <h2>A Small Moment Makes a Big Memory</h2>
                    <p>소중한 반려견의 하루를 24시간 스마트하게 트래킹하고 감동적인 모먼트로 간직하세요.</p>
                  </div>
                  <div className="brand-callout-badge">
                    <PawMark />
                    <strong>KIDOGKIDOG</strong>
                    <span>Smart Pet Cam AI</span>
                  </div>
                  <div className="home2-watermark" aria-hidden="true">KIDOGKIDOG</div>
                </div>
              </div>
            </section>
          )}

          {screen === "profile" && (
            <section className="profile-page">
              <div className="profile-card">
                <div className="profile-head">
                  <div className="profile-avatar">{Array.from(userName.trim() || defaultUserName)[0]}</div>
                  <div>
                    <span>마이페이지</span>
                    <strong>{profileUserNameDraft.trim() || userName.trim() || defaultUserName}</strong>
                  </div>
                </div>

                <label className="profile-field">
                  <span>사용자 이름</span>
                  <input
                    value={profileUserNameDraft}
                    maxLength={12}
                    onChange={(event) => {
                      setProfileUserNameDraft(event.target.value);
                      setProfileNotice("");
                    }}
                    placeholder="사용자 이름"
                  />
                </label>

                <label className="profile-field">
                  <span>반려동물 이름</span>
                  <input
                    value={profilePetNameDraft}
                    maxLength={12}
                    onChange={(event) => {
                      setProfilePetNameDraft(event.target.value);
                      setProfileNotice("");
                    }}
                    placeholder="반려동물 이름"
                  />
                </label>

                <label className="profile-field">
                  <span>알림 받고 싶은 행동</span>
                  <textarea
                    value={profileNotificationDraft}
                    onChange={(event) => {
                      setProfileNotificationDraft(event.target.value);
                      setProfileNotice("");
                    }}
                    placeholder="예: 밥 먹는 장면, 물 마시는 장면, 오래 움직이지 않는 상황"
                    rows={4}
                  />
                </label>
                <div className="profile-actions">
                  {profileNotice && <span>{profileNotice}</span>}
                  <button className="primary-button" type="button" onClick={saveProfile}>
                    <Icon>save</Icon>
                    저장
                  </button>
                </div>
              </div>
            </section>
          )}

          {screen === "chunkPlayback" && (
            <section className="playback-page stack">
              <div className="playback-head">
                <button className="secondary-button" onClick={() => go("recordings")}>
                  <Icon>arrow_back</Icon>
                  녹화 목록으로
                </button>
                <strong>{activeRecording.videoId ? `${videoTitle(activeRecording.videoId)} 재생` : "녹화 영상 재생"}</strong>
              </div>
              <div className="playback-grid">
                <div className="stack">
                  <VideoPanel
                    label={activeRecording.playbackStartSeconds !== undefined ? "행동 구간 자동 점프" : "GCS 청크 재생"}
                    camera={activeRecording.note || `${videoTitle(activeRecording.videoId)} · ${activeRecording.time}`}
                    time={activeRecording.recordedAt
                      ? (activeRecording.playbackStartSeconds !== undefined ? addSecondsToClockTime(activeRecording.time, activeRecording.playbackStartSeconds) : activeRecording.time)
                      : `영상 시작 후 ${formatSeconds((activeRecording.startSeconds ?? 0) + (activeRecording.playbackStartSeconds ?? 0))}`}
                    videoUrl={activeRecording.videoUrl}
                    startAtSeconds={activeRecording.playbackStartSeconds}
                    wide
                    onEnded={() => {
                      const chunks = currentVideoRecordings.length > 0 ? currentVideoRecordings : recordingItems;
                      const index = chunks.findIndex((item) => item.id === activeRecording.id);
                      if (index >= 0 && index + 1 < chunks.length) setActiveRecording(chunks[index + 1]);
                    }}
                  />
                  <ChunkTimeline chunks={currentVideoRecordings} activeId={activeRecording.id} onSelect={setActiveRecording} />
                  <div className="chunk-info-grid">
                    <Metric icon="movie" label="원본 영상" value={videoTitle(activeRecording.videoId)} />
                    <Metric icon="schedule" label="현재 구간" value={`${activeRecording.recordedAt ? activeRecording.time : `영상 ${activeRecording.time}`} · ${recordingItems.find((item) => item.id === activeRecording.id)?.duration ?? activeRecording.duration}`} />
                  </div>
                  <div className="button-row">
                    <button className="secondary-button" onClick={() => stepRecording(-1)}><Icon>skip_previous</Icon>이전 청크</button>
                    <button className="primary-button" onClick={() => stepRecording(1)}>다음 청크<Icon>skip_next</Icon></button>
                  </div>
                </div>
                <aside className="side-panel">
                  <BehaviorEventPanel videoEvents={activeVideoEvents} chunkEvents={activeRecordingEvents} recording={activeRecording} recordings={recordingItems} />
                  <button className="primary-button" onClick={() => {
                    setQuery(`${activeRecording.videoId || "이 영상"} ${activeRecording.time} 근처 장면`);
                    go("search");
                  }}>
                    <Icon>search</Icon>
                    이 구간에서 AI 검색
                  </button>
                  <p className="section-kicker">같은 영상의 구간 {currentVideoRecordings.length || recordingItems.length}개</p>
                  <div className="side-results">
                    {(currentVideoRecordings.length > 0 ? currentVideoRecordings : recordingItems).map((recording) => (
                      <button className={recording.id === activeRecording.id ? "side-result active" : "side-result"} key={recording.id} onClick={() => setActiveRecording(recording)}>
                        <div style={recording.thumbnailUrl ? { backgroundImage: `url(${recording.thumbnailUrl})` } : { background: gradients[recording.thumb] }} />
                        <span>{recording.recordedAt ? recording.time : `영상 ${recording.time}`}</span>
                        <strong>{recording.note || recording.id}</strong>
                      </button>
                    ))}
                  </div>
                </aside>
              </div>
            </section>
          )}

          {screen === "searchPlayback" && activeResult && playbackResult && (
            <section className="playback-page stack">
              <div className="playback-head">
                <button className="secondary-button" onClick={() => go("search")}>
                  <Icon>arrow_back</Icon>
                  검색으로
                </button>
                <strong>검색 결과 재생</strong>
              </div>
              <div className="playback-grid">
                <div className="stack">
                  <VideoPanel
                    key={`${playbackResult.id}-${playbackRevision}`}
                    label="검색 결과 구간 재생"
                    camera={playbackResult.note}
                    time={playbackResult.displayDateTime || playbackResult.time}
                    videoUrl={playbackResult.videoUrl}
                    startAtSeconds={playbackResult.playbackStartSeconds ?? playbackResult.seekStartSeconds}
                    playbackSegments={searchPlaybackSegments(playbackResult, recordingItems)}
                    wide
                  />
                  {resultQueryType === "sequence" ? (
                    <SequenceNowCard result={activeResult} index={Math.max(0, visibleResults.findIndex((item) => item.id === activeResult.id))} total={visibleResults.length} />
                  ) : (
                    <Timeline
                      activeResult={playbackResult}
                      results={activeResult.relatedScenes?.length ? activeResult.relatedScenes : [activeResult]}
                      onSelect={setActiveScene}
                    />
                  )}
                  <div className="button-row">
                    <button className="secondary-button" onClick={() => stepResult(-1)}><Icon>skip_previous</Icon>{resultQueryType === "sequence" ? "이전 단계" : "이전 결과"}</button>
                    <button className="secondary-button" onClick={() => setPlaybackRevision((revision) => revision + 1)}><Icon>replay</Icon>이 구간 다시 재생</button>
                    <button className="primary-button" onClick={() => stepResult(1)}>{resultQueryType === "sequence" ? "다음 단계" : "다음 결과"}<Icon>skip_next</Icon></button>
                  </div>
                </div>
                {resultQueryType === "sequence" ? (
                  <SequenceSide results={visibleResults} activeId={activeResult.id} question={submittedQuery} answer={answer} onSelect={selectResult} />
                ) : (
                <aside className="side-panel">
                  <div className="answer-card compact">
                    <div className="brand-mark answer-mark"><PawMark /></div>
                    <div>
                      <span>AI 답변</span>
                      {submittedQuery && <p className="answer-question">질문 · {submittedQuery}</p>}
                      <p>{answer || `${playbackResult.displayDateTime || playbackResult.time} 시각에서 ${playbackResult.note}이 확인됐어요.`}</p>
                    </div>
                  </div>
                  <p className="section-kicker">검색된 영상 {visibleResults.length}개</p>
                  <div className="side-results">
                    {visibleResults.map((result) => (
                      <button className={result.id === activeResult.id ? "side-result active" : "side-result"} key={result.id} onClick={() => selectResult(result)}>
                        <div style={result.thumbnailUrl ? { backgroundImage: `url(${result.thumbnailUrl})` } : { background: gradients[result.thumb] }} />
                        <span>{result.displayDateTime || result.time}</span>
                        <strong>{result.note}</strong>
                      </button>
                    ))}
                  </div>
                </aside>
                )}
              </div>
            </section>
          )}
        </div>
      </main>
    </div>
  );
}

function VideoPanel({
  label,
  camera,
  time,
  videoUrl,
  startAtSeconds = 0,
  playbackSegments,
  wide = false,
  showControls = true,
  loop = false,
  onEnded,
}: {
  label: string;
  camera: string;
  time: string;
  videoUrl?: string;
  startAtSeconds?: number;
  playbackSegments?: PlaybackSegment[];
  wide?: boolean;
  showControls?: boolean;
  loop?: boolean;
  onEnded?: () => void;
}) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [segmentIndex, setSegmentIndex] = useState(0);
  const segment = playbackSegments?.[segmentIndex];
  const currentVideoUrl = segment?.videoUrl ?? videoUrl;
  const requestedStart = segment?.startAtSeconds ?? startAtSeconds;
  const safeStartAtSeconds = Math.max(0, Number.isFinite(requestedStart) ? requestedStart : 0);
  const videoKey = `${currentVideoUrl || "empty"}-${safeStartAtSeconds}-${segmentIndex}`;
  const [portraitRatio, setPortraitRatio] = useState<number | null>(null);

  function finishSegment(video: HTMLVideoElement) {
    if (!playbackSegments?.length) return;
    if (segmentIndex + 1 < playbackSegments.length) {
      setSegmentIndex((current) => current === segmentIndex ? current + 1 : current);
    } else {
      video.pause();
      if (segment && video.currentTime < segment.endAtSeconds && segment.endAtSeconds <= video.duration) {
        video.currentTime = segment.endAtSeconds;
      }
    }
  }

  useEffect(() => {
    const video = videoRef.current;
    if (!video || !currentVideoUrl) return;

    const seek = () => {
      try {
        if (safeStartAtSeconds > 0) {
          const canSeek = !Number.isFinite(video.duration) || safeStartAtSeconds < video.duration;
          if (!canSeek) return;
          video.currentTime = safeStartAtSeconds;
        }
        void video.play().catch(() => undefined);
      } catch {
        // Keep the player visible even if the browser cannot seek this media URL.
      }
    };

    if (video.readyState >= HTMLMediaElement.HAVE_METADATA) {
      seek();
      return;
    }

    video.addEventListener("loadedmetadata", seek, { once: true });
    return () => video.removeEventListener("loadedmetadata", seek);
  }, [safeStartAtSeconds, currentVideoUrl, segmentIndex]);

  return (
    <div
      className={`${wide ? "video-panel wide" : "video-panel"} ${currentVideoUrl ? "with-media" : ""} ${portraitRatio ? "portrait" : ""}`}
      style={portraitRatio ? ({ "--video-ar": portraitRatio, aspectRatio: String(portraitRatio) } as CSSProperties) : undefined}
    >
      {currentVideoUrl ? (
        <video
          key={videoKey}
          ref={videoRef}
          className="video-player"
          onLoadedMetadata={(event) => {
            // 세로 영상은 16:9 칸에서 위아래가 잘리므로 영상 비율대로 패널을 바꾼다. 가로 영상은 기존 모양 그대로 둔다.
            const { videoWidth, videoHeight } = event.currentTarget;
            setPortraitRatio(videoWidth > 0 && videoHeight > videoWidth * 1.05 ? videoWidth / videoHeight : null);
          }}
          src={currentVideoUrl}
          controls={showControls}
          autoPlay
          muted
          playsInline
          loop={loop}
          onTimeUpdate={(event) => {
            if (segment && event.currentTarget.currentTime >= segment.endAtSeconds - 0.08) {
              finishSegment(event.currentTarget);
            }
          }}
          onPlay={(event) => {
            if (!segment || event.currentTarget.currentTime < segment.endAtSeconds - 0.08) return;
            if (segmentIndex > 0) {
              setSegmentIndex(0);
            } else {
              event.currentTarget.currentTime = segment.startAtSeconds;
            }
          }}
          onEnded={(event) => {
            if (playbackSegments?.length) finishSegment(event.currentTarget);
            else onEnded?.();
          }}
        />
      ) : (
        <div className="video-gradient" />
      )}
      <div className="video-badge"><span />{label}</div>
      <div className="video-time">{time}</div>
      {camera && <div className="video-camera"><Icon>videocam</Icon>{camera}</div>}
      <div className="video-controls">
        <button><Icon>volume_up</Icon></button>
        <button><Icon>fullscreen</Icon></button>
      </div>
    </div>
  );
}

function Metric({ icon, label, value }: { icon: string; label: string; value: string }) {
  return (
    <div className="metric">
      <div><Icon>{icon}</Icon></div>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function DateFilter({
  selectedYear,
  setSelectedYear,
  selectedMonth,
  setSelectedMonth,
  selectedDay,
  setSelectedDay,
  compact = false,
}: {
  selectedYear: number;
  setSelectedYear: (year: number) => void;
  selectedMonth: number;
  setSelectedMonth: (month: number) => void;
  selectedDay: number;
  setSelectedDay: (day: number) => void;
  compact?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const daysInMonth = new Date(selectedYear, selectedMonth, 0).getDate();
  const firstDay = new Date(selectedYear, selectedMonth - 1, 1).getDay();
  const leadingBlanks = firstDay === 0 ? 6 : firstDay - 1;
  const calendarCells = [
    ...Array.from({ length: leadingBlanks }, (_, index) => ({ key: `blank-${index}`, day: null })),
    ...Array.from({ length: daysInMonth }, (_, index) => ({ key: `day-${index + 1}`, day: index + 1 })),
  ];
  const weekDays = getWeekDays(selectedYear, selectedMonth, selectedDay);

  function selectDay(day: number) {
    setSelectedDay(day);
    setOpen(false);
  }

  function selectDate(year: number, month: number, day: number) {
    setSelectedYear(year);
    setSelectedMonth(month);
    setSelectedDay(day);
    setOpen(false);
  }

  function moveMonth(delta: number) {
    let nextYear = selectedYear;
    let nextMonth = selectedMonth + delta;

    if (nextMonth < 1) {
      nextMonth = 12;
      nextYear -= 1;
    }

    if (nextMonth > 12) {
      nextMonth = 1;
      nextYear += 1;
    }

    setSelectedYear(nextYear);
    setSelectedMonth(nextMonth);
    const nextMonthDays = new Date(nextYear, nextMonth, 0).getDate();
    if (selectedDay > nextMonthDays) setSelectedDay(nextMonthDays);
  }

  return (
    <div className={compact ? "date-filter compact" : "date-filter"}>
      <button className={open ? "date-label active" : "date-label"} type="button" onClick={() => setOpen((value) => !value)}>
        <Icon>calendar_today</Icon>
        {selectedYear}년 {selectedMonth}월 {selectedDay}일
        <Icon>{open ? "expand_less" : "expand_more"}</Icon>
      </button>
      {!compact && (
        <div className="day-row">
          {weekDays.map((date) => {
            const active = date.year === selectedYear && date.month === selectedMonth && date.day === selectedDay;
            return (
              <button className={active ? "day active" : "day"} key={`${date.year}-${date.month}-${date.day}`} type="button" onClick={() => selectDate(date.year, date.month, date.day)}>
                <span>{date.weekday}</span>
                <strong>{date.day}</strong>
              </button>
            );
          })}
        </div>
      )}
      {open && (
        <div className="calendar-popover">
          <div className="calendar-head">
            <button type="button" onClick={() => moveMonth(-1)} disabled={selectedMonth === 1} aria-label="이전 달">
              <Icon>chevron_left</Icon>
            </button>
            <strong>{selectedYear}년 {selectedMonth}월</strong>
            <button type="button" onClick={() => moveMonth(1)} disabled={selectedMonth === 12 && selectedYear >= 2026} aria-label="다음 달">
              <Icon>chevron_right</Icon>
            </button>
          </div>
          <div className="calendar-weekdays">
            {["월", "화", "수", "목", "금", "토", "일"].map((weekday) => (
              <span key={weekday}>{weekday}</span>
            ))}
          </div>
          <div className="calendar-grid">
            {calendarCells.map((cell) => (
              cell.day ? (
                <button className={cell.day === selectedDay ? "calendar-day active" : "calendar-day"} key={cell.key} type="button" onClick={() => selectDay(cell.day)}>
                  {cell.day}
                </button>
              ) : (
                <span className="calendar-blank" key={cell.key} />
              )
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function TimeChips({ value, onChange, compact = false }: { value: TimeFilter; onChange: (value: TimeFilter) => void; compact?: boolean }) {
  const chips: Array<{ value: TimeFilter; label: string }> = [
    { value: "all", label: "전체" },
    { value: "오전", label: "오전" },
    { value: "오후", label: "오후" },
    { value: "저녁", label: "저녁" },
    { value: "야간", label: "야간" },
  ];

  return (
    <div className={compact ? "time-chips compact" : "time-chips"}>
      {chips.map((chip) => (
        <button className={chip.value === value ? "chip active" : "chip"} key={chip.value} onClick={() => onChange(chip.value)}>
          {chip.label}
        </button>
      ))}
    </div>
  );
}

function TimeRangeBar({
  startHour,
  endHour,
  onChange,
}: {
  startHour: number;
  endHour: number;
  onChange: (startHour: number, endHour: number) => void;
}) {
  const startPct = (startHour / 24) * 100;
  const endPct = (endHour / 24) * 100;
  const thumbSize = 18;
  const thumbRadius = thumbSize / 2;
  const startOffset = thumbRadius - (startPct / 100) * thumbSize;
  const endOffset = thumbRadius - (endPct / 100) * thumbSize;

  function updateStart(value: number) {
    onChange(Math.min(value, endHour - 1), endHour);
  }

  function updateEnd(value: number) {
    onChange(startHour, Math.max(value, startHour + 1));
  }

  return (
    <div className="time-range">
      <div className="time-range-labels">
        <strong>{formatHour(startHour)}</strong>
        <span>{formatHourRange(startHour, endHour)}</span>
        <strong>{formatHour(endHour)}</strong>
      </div>
      <div className="range-slider">
        <div className="range-track" />
        <div
          className="range-fill"
          style={{
            left: `calc(${startPct}% + ${startOffset}px)`,
            width: `calc(${endPct - startPct}% + ${endOffset - startOffset}px)`,
          }}
        />
        <input
          aria-label="검색 시작 시간"
          min="0"
          max="23"
          step="1"
          type="range"
          value={startHour}
          onChange={(event) => updateStart(Number(event.target.value))}
        />
        <input
          aria-label="검색 종료 시간"
          min="1"
          max="24"
          step="1"
          type="range"
          value={endHour}
          onChange={(event) => updateEnd(Number(event.target.value))}
        />
      </div>
      <div className="time-range-scale">
        <span>00</span>
        <span>06</span>
        <span>12</span>
        <span>18</span>
        <span>24</span>
      </div>
    </div>
  );
}

function BehaviorHighlights({
  items,
  petName,
  onOpen,
}: {
  items: Array<{ event: BehaviorEvent; recording: Recording }>;
  petName: string;
  onOpen: (recording: Recording, event?: BehaviorEvent) => void;
}) {
  if (items.length === 0) {
    return null;
  }

  return (
    <section className="behavior-strip">
      <div className="behavior-strip-head">
        <span><Icon filled>auto_awesome</Icon><i className="home2-script">{petName === "코코" ? "Coco's little moments" : "Little moments"}</i><em className="home2-kicker-ko">주요 행동</em></span>
        <strong>눈에 띄는 순간 {items.length}개</strong>
      </div>
      {/* 다섯 장이면 첫 장을 크게 두어 빈칸 없이 채운다. */}
      <div className={items.length === 5 ? "behavior-row featured" : "behavior-row"}>
        {items.map(({ event, recording }) => {
          const frames = event.source_frames ?? [];
          const frameKey = frames[Math.floor(frames.length / 2)]?.s3_key;
          const thumbnailUrl = frameKey
            ? resizedThumbnailUrl(mediaUrl(`/media/s3?key=${encodeURIComponent(frameKey)}`))
            : recording.thumbnailUrl;

          return (
            <button className="behavior-card" type="button" key={`${event.id}-${recording.id}`} onClick={() => onOpen(recording, event)}>
              <div className="behavior-thumb" style={{ background: gradients[recording.thumb] }}>
                {thumbnailUrl && <img src={thumbnailUrl} alt="" loading="lazy" />}
                <span className="behavior-time">{[behaviorTimeLabel(event, recording), recording.period].filter(Boolean).join(" · ")}</span>
                <span className="behavior-play"><Icon filled>play_arrow</Icon></span>
              </div>
              <div className="behavior-body">
                <strong>{event.action || "행동"}</strong>
                <p>{event.summary || `${petName}의 행동 변화가 감지된 구간입니다.`}</p>
                <div className="behavior-tags">
                  {recording.videoId && <span><Icon>movie</Icon>{videoTitle(recording.videoId)}</span>}
                  {event.target_object && <em>{event.target_object}</em>}
                </div>
              </div>
            </button>
          );
        })}
      </div>
    </section>
  );
}

/** 묶음의 시간 범위. 청크 위치를 알면 영상 전체 기준, 모르면(같은 청크 안) 청크 안 초로 말한다. */
function groupTimeLabel(videoStart: number | undefined, videoEnd: number | undefined, members: BehaviorEvent[]) {
  if (videoStart !== undefined && videoEnd !== undefined) {
    return `영상 ${formatSeconds(videoStart)} ~ ${formatSeconds(videoEnd)} · 비슷한 장면 ${members.length}건`;
  }
  const start = Math.min(...members.map((member) => member.start_time ?? 0));
  const end = Math.max(...members.map((member) => member.end_time ?? member.start_time ?? 0));
  return `${start.toFixed(1)}초 ~ ${end.toFixed(1)}초 · 비슷한 장면 ${members.length}건`;
}

function groupMemberTimeLabel(event: BehaviorEvent, recordings: Recording[]) {
  const offset = behaviorEventPosition(event, recordings).chunkStartSeconds;
  if (offset === undefined || event.start_time === undefined) return behaviorVideoTimeLabel(event);
  return `영상 ${formatSeconds(offset + event.start_time)} ~ ${formatSeconds(offset + (event.end_time ?? event.start_time))}`;
}

function BehaviorEventPanel({
  videoEvents,
  chunkEvents,
  recording,
  recordings,
}: {
  videoEvents: BehaviorEvent[];
  chunkEvents: BehaviorEvent[];
  recording: Recording;
  recordings: Recording[];
}) {
  const summaryEvents = videoEvents.length > 0 ? videoEvents : chunkEvents;
  const summaryGroups = groupEventsForDisplay(summaryEvents, recordings);

  return (
    <div className="chunk-events">
      <div className="chunk-events-head">
        <span>이 영상에서 발견한 행동 요약</span>
        <strong>{summaryGroups.length}개</strong>
      </div>
      {summaryEvents.length > 0 ? (
        <div className="chunk-event-list">
          {summaryGroups.slice(0, 5).map((group) => {
            const event = group.representative;
            const grouped = group.members.length > 1;

            return (
            <div className="chunk-event-row" key={`${event.id}-${recording.id}`}>
              <div>
                <span className="chunk-event-time">
                  {grouped ? groupTimeLabel(group.videoStart, group.videoEnd, group.members) : groupMemberTimeLabel(event, recordings)}
                </span>
                <strong>{behaviorTitle(event)}</strong>
                <p>{event.summary || "행동 변화가 감지됐어요."}</p>
                {grouped && (
                  <details className="chunk-event-group">
                    <summary>묶인 기록 {group.members.length}건 보기</summary>
                    <ul>
                      {group.members.map((member) => (
                        <li key={member.id}>
                          {groupMemberTimeLabel(member, recordings)} · {behaviorTitle(member)}
                        </li>
                      ))}
                    </ul>
                  </details>
                )}
              </div>
            </div>
            );
          })}
        </div>
      ) : (
        <p className="chunk-event-empty">이 영상에는 아직 주요 행동 메타데이터가 없습니다.</p>
      )}
    </div>
  );
}

function RecordingsStatus({ loading, failed, notice, onRetry }: { loading: boolean; failed: boolean; notice: string; onRetry: () => void }) {
  if (loading) {
    return (
      <div className="empty-state">
        <Icon filled>hourglass_top</Icon>
        <strong>녹화 영상을 불러오는 중이에요</strong>
        <p>{notice || "GCS 청크 목록을 확인하고 있습니다."}</p>
      </div>
    );
  }

  if (failed) {
    return (
      <div className="empty-state">
        <Icon filled>cloud_off</Icon>
        <strong>{notice}</strong>
        <p>서버가 응답하지 않습니다. 잠시 후 다시 시도해주세요.</p>
        <button className="secondary-button" type="button" onClick={onRetry}>다시 시도</button>
      </div>
    );
  }

  return (
    <div className="empty-state">
      <Icon filled>videocam_off</Icon>
      <strong>선택한 날짜와 시간대에 녹화 영상이 없어요</strong>
      <p>다른 날짜나 시간대를 선택해보세요.</p>
    </div>
  );
}

function HomeClipTile({ clip, eventCount = 0, chunkCount = 1, onOpen }: { clip: Recording; eventCount?: number; chunkCount?: number; onOpen: () => void }) {
  const dateLabel = formatDateLabel(clip.recordingDate);

  return (
    <button className="home-clip" type="button" onClick={onOpen} aria-label={`${clip.time} 녹화 영상 재생`}>
      <div
        className={clip.thumbnailUrl ? "home-clip-thumb has-image" : "home-clip-thumb"}
        style={clip.thumbnailUrl ? { backgroundImage: `url(${clip.thumbnailUrl})` } : { background: gradients[clip.thumb] }}
      >
        <span className="home-clip-duration">{clip.duration}</span>
        <span className="home-clip-play"><Icon filled>play_arrow</Icon></span>
      </div>
      <div className="home-clip-body">
        <strong>{clip.time}</strong>
        <span className="home-clip-meta">
          {eventCount > 0 && <em>이벤트 {eventCount}</em>}
          {dateLabel && <small>{dateLabel}</small>}
        </span>
        <div className="clip-info-pills">
          <span className="clip-source-pill"><Icon>movie</Icon>{videoTitle(clip.videoId)}</span>
          {chunkCount > 1 && <span className="clip-type-pill"><Icon>view_timeline</Icon>{chunkCount}개 구간</span>}
        </div>
      </div>
    </button>
  );
}

function ClipCard({ clip, eventCount = 0, onOpen }: { clip: Recording; eventCount?: number; onOpen: () => void }) {
  const motionClass = clip.motion === "높음" ? "high" : clip.motion === "보통" ? "medium" : "low";

  return (
    <button className="clip-card" onClick={onOpen} type="button">
      <div className={clip.thumbnailUrl ? "thumb has-image" : "thumb"} style={clip.thumbnailUrl ? { backgroundImage: `url(${clip.thumbnailUrl})` } : { background: gradients[clip.thumb] }}>
        <span className="time-pill">{clip.recordedAt ? clip.time : `영상 ${clip.time}`}</span>
        <span className="duration-pill">{clip.duration}</span>
        <span className={`motion-pill ${motionClass}`}><i />{clip.motion}</span>
        {eventCount > 0 && <span className="event-badge"><Icon filled>auto_awesome</Icon>{eventCount}</span>}
        <div className="play-circle"><Icon filled>play_arrow</Icon></div>
      </div>
      <div className="clip-card-footer">
        <div className="clip-info-pills">
          <span className="clip-source-pill"><Icon>movie</Icon>{videoTitle(clip.videoId)}</span>
          <span className="clip-type-pill"><Icon>cloud</Icon>GCS chunk</span>
        </div>
        <div className="tag-row">{tagList(clip.tags)}</div>
      </div>
    </button>
  );
}

function VideoCard({ group, eventCount = 0, onOpen }: { group: VideoGroup; eventCount?: number; onOpen: () => void }) {
  const first = group.chunks[0];
  const chunkCount = group.chunks.length;

  return (
    <button className="clip-card" onClick={onOpen} type="button">
      <div className={first.thumbnailUrl ? "thumb has-image" : "thumb"} style={first.thumbnailUrl ? { backgroundImage: `url(${first.thumbnailUrl})` } : { background: gradients[first.thumb] }}>
        <span className="time-pill">{first.recordedAt ? `${first.recordingDate} ${first.time}` : `영상 ${first.time}`}</span>
        <span className="duration-pill">{formatTotalDuration(group.totalSeconds)}</span>
        {eventCount > 0 && <span className="event-badge"><Icon filled>auto_awesome</Icon>{eventCount}</span>}
        <div className="play-circle"><Icon filled>play_arrow</Icon></div>
      </div>
      <div className="clip-card-footer">
        <div className="clip-info-pills">
          <span className="clip-source-pill"><Icon>movie</Icon>{videoTitle(group.videoId)}</span>
          {chunkCount > 1 && <span className="clip-type-pill"><Icon>view_timeline</Icon>{chunkCount}개 구간</span>}
        </div>
      </div>
    </button>
  );
}

function ChunkTimeline({ chunks, activeId, onSelect }: { chunks: Recording[]; activeId: string; onSelect: (recording: Recording) => void }) {
  if (chunks.length < 2) return null;
  const activeIndex = Math.max(0, chunks.findIndex((chunk) => chunk.id === activeId));

  return (
    <div className="chunk-timeline" aria-label="영상 전체 구간">
      <div className="chunk-timeline-bar">
        {chunks.map((chunk, index) => (
          <button
            key={chunk.id}
            type="button"
            className={index === activeIndex ? "active" : index < activeIndex ? "played" : ""}
            style={{ flexGrow: chunk.durationSeconds ?? 60 }}
            title={`${index + 1}번째 구간 · ${chunk.time}`}
            onClick={() => onSelect(chunk)}
          />
        ))}
      </div>
      <span>{activeIndex + 1} / {chunks.length} 구간 · 끝나면 다음 구간으로 이어서 재생돼요</span>
    </div>
  );
}

function VideoChoices({ ids, onChoose }: { ids: string[] | null; onChoose?: (id: string) => void }) {
  if (!ids?.length) return null;
  return (
    <div className="clarification-options">
      {ids.length <= 5 ? ids.map(id => (
        <button key={id} type="button" disabled={!onChoose} onClick={() => onChoose?.(id)}>
          {videoTitle(id)}
        </button>
      )) : (
        <select aria-label="이어서 검색할 영상" value="" disabled={!onChoose}
          onChange={event => onChoose?.(event.target.value)}>
          <option value="" disabled>영상 선택</option>
          {ids.map(id => <option key={id} value={id}>{videoTitle(id)}</option>)}
        </select>
      )}
    </div>
  );
}

function FollowupQuestions({ items, onAsk }: { items: Followup[]; onAsk?: (item: Followup) => void }) {
  if (!items.length) return null;
  return (
    <section className="followup-questions" aria-label="이어서 물어보세요">
      <strong>이어서 물어보세요 · {videoTitle(items[0].video_id)}</strong>
      <div className="clarification-options">
        {items.map(item => (
          <button key={item.query} type="button" disabled={!onAsk} onClick={() => onAsk?.(item)}>
            {item.query}
          </button>
        ))}
      </div>
    </section>
  );
}

type PastTurnData = {
  followups: Followup[];
  id: number;
  query: string;
  answer: string;
  type: "sequence" | "search" | "aggregate";
  aggregate: AggregateResult | null;
  excluded: number;
  timeline: boolean;
  videoChoices: string[] | null;
  results: SearchResult[];
};

/** 대화에서 이미 지나간 질문과 그 결과. 카드를 누르면 오른쪽 플레이어가 그 장면으로 바뀐다. */
function PastTurn({ turn, activeId, onOpen, onChoose, onFollowup }: { onFollowup?: (item: Followup) => void; turn: PastTurnData; onChoose?: (id: string) => void; activeId?: string; onOpen: (result: SearchResult) => void }) {
  return (
    <div className="home2-turn past">
      <div className="home2-userq"><span>{turn.query}</span></div>
      {turn.type === "search" && (
        <div className="answer-card">
          <div className="brand-mark answer-mark"><PawMark /></div>
          <div>
            <span>검색 답변</span>
            <p>{turn.answer}</p>
            <VideoChoices ids={turn.videoChoices} onChoose={onChoose} />
          </div>
        </div>
      )}
      {turn.type === "aggregate" && turn.aggregate ? (
        <AggregatePanel aggregate={turn.aggregate} answer={turn.answer} question={turn.query} results={turn.results} activeId={activeId} onOpen={onOpen} />
      ) : turn.type === "sequence" ? (
        <SequencePanel timeline={turn.timeline} answer={turn.answer} question={turn.query} results={turn.results} activeId={activeId} excludedCount={turn.excluded} onOpen={onOpen} />
      ) : (
        turn.results.length > 0 && (
          <>
            <div className="result-header"><strong>{turn.results[0]?.matchLevel === "incident_candidate" ? "사고 장면 후보" : "관련 장면"} {turn.results.length}개</strong></div>
            <div className="result-grid">
              {turn.results.map((result) => (
                <ResultCard key={result.id} result={result} active={result.id === activeId} onOpen={() => onOpen(result)} />
              ))}
            </div>
          </>
        )
      )}
      <FollowupQuestions items={turn.followups} onAsk={onFollowup} />
    </div>
  );
}

function ResultCard({ result, active = false, onOpen }: { result: SearchResult; active?: boolean; onOpen: () => void }) {
  const score = result.score.toFixed(3);
  const showBehavior = result.matchLevel === "incident_candidate" || result.matchLevel === "state_scene" || result.matchLevel === "recommended_scene";

  return (
    <button className={active ? "result-card active" : "result-card"} onClick={onOpen} aria-pressed={active}>
      <div className={result.thumbnailUrl ? "thumb has-image" : "thumb"} style={result.thumbnailUrl ? { backgroundImage: `url(${result.thumbnailUrl})` } : { background: gradients[result.thumb] }}>
        <span className="datetime-pill">
          {result.dateLabel && <small>{result.dateLabel}</small>}
          <strong>{result.clockTime || result.time}</strong>
        </span>
        <span className="score-pill">{result.matchLevel === "object_label" ? "객체 감지" : MATCH_LABELS[result.matchLevel ?? ""] ?? `유사도 ${score}`}</span>
        <div className="play-circle"><Icon filled>play_arrow</Icon></div>
      </div>
      <div className="result-body">
        <strong>{result.matchLevel === "recommended_scene" && "추천 이유 · "}{showBehavior ? result.summary : result.note}</strong>
        <p>{[result.videoId && videoTitle(result.videoId), result.chunkLabel, result.offsetLabel].filter(Boolean).join(" · ")}</p>
        {showBehavior ? <p>{result.note}</p> : <div className="tag-row">{tagList(result.objects)}</div>}
      </div>
    </button>
  );
}

function clockToSeconds(clock?: string) {
  const parts = (clock ?? "").split(":").map(Number);
  if (parts.length === 2 && parts.every(Number.isFinite)) return parts[0] * 60 + parts[1];
  if (parts.length === 3 && parts.every(Number.isFinite)) return parts[0] * 3600 + parts[1] * 60 + parts[2];
  return null;
}

/** 같은 날짜의 두 장면 사이 간격(초). 날짜가 다르거나 시각을 알 수 없으면 null. */
function resultGapSeconds(from: SearchResult, to: SearchResult) {
  if ((from.dateLabel ?? "") !== (to.dateLabel ?? "")) return null;
  if (!from.dateLabel && from.videoId !== to.videoId) return null;
  const a = clockToSeconds(from.clockTime || from.time);
  const b = clockToSeconds(to.clockTime || to.time);
  if (a === null || b === null) return null;
  return b - a;
}

function formatGap(seconds: number) {
  const abs = Math.abs(seconds);
  const sign = seconds < 0 ? "-" : "+";
  if (abs < 60) return `${sign}${abs}초`;
  const minutes = Math.floor(abs / 60);
  const rest = abs % 60;
  return `${sign}${minutes}분${rest ? ` ${rest}초` : ""}`;
}

function stepLetter(index: number) {
  return String.fromCharCode(65 + (index % 26));
}

/** 시퀀스 단계들의 시각 관계를 한 줄 축으로 보여준다. 모든 단계의 시각을 알 수 있을 때만 그린다. */
function SequenceAxis({
  results,
  activeId,
  onOpen,
}: {
  results: SearchResult[];
  activeId?: string;
  onOpen: (result: SearchResult) => void;
}) {
  if (results.length < 2) return null;
  const base = results[0];
  const offsets = results.map((result, index) => (index === 0 ? 0 : resultGapSeconds(base, result)));
  if (offsets.some((value) => value === null)) return null;

  const values = offsets as number[];
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = Math.max(max - min, 1);
  const position = (value: number) => 8 + ((value - min) / span) * 84;

  return (
    <div className="seq-axis" role="group" aria-label="단계별 시각 관계">
      <div className="seq-axis-head">
        <strong>시간 관계</strong>
        <span>{[base.dateLabel, results[0].clockTime || results[0].time].filter(Boolean).join(" ")} 부터 {formatGap(max - min).replace("+", "")}</span>
      </div>
      <div className="seq-axis-track">
        <span className="seq-axis-line" />
        {results.map((result, index) => (
          <button
            type="button"
            key={result.id}
            className={result.id === activeId ? "seq-axis-point active" : "seq-axis-point"}
            style={{ left: `${position(values[index])}%` }}
            onClick={() => onOpen(result)}
            aria-label={`${stepLetter(index)} ${result.clockTime || result.time} 구간 재생`}
          >
            <span className="seq-axis-label"><b>{stepLetter(index)}</b>{result.clockTime || result.time}</span>
          </button>
        ))}
      </div>
    </div>
  );
}

function aggregateRangeLabel(interval: AggregateInterval) {
  return `${formatSeconds(interval.start_time)} - ${formatSeconds(interval.end_time)}`;
}

function AggregatePanel({
  aggregate,
  answer,
  question,
  results,
  activeId,
  onOpen,
}: {
  aggregate: AggregateResult;
  answer: string;
  question: string;
  results: SearchResult[];
  activeId?: string;
  onOpen: (result: SearchResult) => void;
}) {
  const intervals = aggregate.intervals ?? [];
  const matchResult = (interval: AggregateInterval) =>
    results.find(
      (result) =>
        result.videoId === interval.video_id &&
        result.eventStart !== undefined &&
        result.eventStart === interval.start_time && result.eventEnd === interval.end_time,
    );
  const playableCount = intervals.filter((interval) => matchResult(interval)).length;
  const range = aggregate.time_range;
  const rangeLabel = range ? formatHourRange(range.start_hour, range.end_hour) : "전체 시간";

  return (
    <section className="agg-panel">
      <div className="agg-top">
        <div className="agg-count">
          <span className="agg-count-label">감지된 횟수</span>
          <strong>{aggregate.count}<small>회</small></strong>
        </div>
        <div className="agg-basis">
          {question && <p className="agg-question">질문 · {question}</p>}
          <div className="agg-chips">
            <span>기준 · 감지된 행동 구간</span>
            <span>{aggregate.recording_date || "전체 날짜"}</span>
            <span>{rangeLabel}</span>
          </div>
          <p className="agg-warn"><Icon>info</Icon>감지된 행동 구간을 기준으로 센 값이에요. 실제 행동 횟수는 영상을 확인해 주세요.</p>
          {answer && <p className="agg-answer">{answer}</p>}
        </div>
      </div>

      <div className="agg-list-head">
        <h4>발생 목록</h4>
        <span>시간순{playableCount < intervals.length ? ` · 미리보기·재생은 ${playableCount}개 구간만 제공돼요` : " · 구간을 누르면 재생"}</span>
      </div>
      <ol className="agg-list">
        {intervals.map((interval, index) => {
          const result = matchResult(interval);
          const body = (
            <>
              <span className="agg-no">{index + 1}</span>
              <div
                className="agg-thumb"
                style={result?.thumbnailUrl ? { backgroundImage: `url(${result.thumbnailUrl})` } : undefined}
              >
                {result && <span className="agg-thumb-play"><Icon filled>play_arrow</Icon></span>}
              </div>
              <span className="agg-info">
                <strong>{result ? (result.displayDateTime || result.clockTime || result.time) : `${interval.video_id}`}</strong>
                <small>{result ? `구간 ${aggregateRangeLabel(interval)}` : `구간 ${aggregateRangeLabel(interval)} · 미리보기 없음`}</small>
              </span>
              {result && <span className="agg-play"><Icon filled>play_circle</Icon>구간 재생</span>}
            </>
          );

          return (
            <li key={`${interval.video_id}-${interval.start_time}-${index}`}>
              {result ? (
                <button
                  type="button"
                  className={result.id === activeId ? "agg-row active" : "agg-row"}
                  onClick={() => onOpen(result)}
                  aria-label={`${index + 1}번째 발생 구간 재생`}
                >
                  {body}
                </button>
              ) : (
                <div className="agg-row static">{body}</div>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}

const timelineLabels: [RegExp, string][] = [
  [/고개.{0,5}(들었|들고|들어|든|듦)/, "고개 들기"],
  [/물.{0,4}(마시|마셔|마셨|마심)/, "물 마시기"],
  [/급식기.{0,12}기다/, "급식 기다리기"],
  [/먹고|먹는|먹었|섭취|식사/, "식사"],
  [/자동차 아래|차 아래|숨는|숨으|숨어/, "숨기"],
  [/뒤척|뒹굴/, "뒹굴기"],
  [/누워|쉬고|휴식/, "휴식"],
  [/탐색|살피|살펴|둘러/, "주변 살피기"],
  [/물속.{0,6}들어|입수/, "입수"],
  [/수영장.{0,8}나[오왔온와]/, "물에서 나오기"],
  [/몸.{0,4}(털|터는)/, "몸 털기"],
  [/헤엄|수영하/, "수영"],
  [/뛰어다|달리|달려/, "달리기"],
  [/걷|걸어|이동/, "이동"],
];

function timelinePreview(results: SearchResult[]) {
  const labels: string[] = [];
  for (const result of results) {
    const text = result.summary ?? "";
    if (/않|아니|못했|불분명|확인하기 어려/.test(text)) continue;
    const label = timelineLabels.find(([pattern]) => pattern.test(text))?.[1];
    if (label && label !== labels[labels.length - 1]) labels.push(label);
    if (labels.length === 5) break;
  }
  return labels.length > 1 ? labels.join(" → ") : "아래에서 행동을 시간순으로 확인하세요.";
}

function SequencePanel({
  timeline,
  answer,
  question,
  results,
  activeId,
  excludedCount,
  onOpen,
}: {
  answer: string;
  question: string;
  results: SearchResult[];
  activeId?: string;
  excludedCount: number;
  timeline: boolean;
  onOpen: (result: SearchResult) => void;
}) {
  return (
    <section className="seq-panel">
      <header className="seq-head">
        <div>
          <span className="seq-eyebrow">순서 검색</span>
          <h3>행동 검색 결과</h3>
          <p>영상에서 확인된 행동을 시간순으로 정리했어요.</p>
        </div>
        <span className="seq-count">{results.length}개 장면</span>
      </header>

      <div className="seq-summary">
        <div className="seq-summary-title"><Icon filled>auto_awesome</Icon>AI 검색 요약</div>
        {question && <small className="seq-question">질문 · {question}</small>}
        {timeline && results.length > 1 ? (
          <>
            <p>{timelinePreview(results)}</p>
            <details className="seq-full-answer" key={question}>
              <summary>상세 설명 보기 · 표시된 장면 {results.length}개</summary>
              <p>{answer}</p>
              {excludedCount > 0 && <small>제외된 장면 {excludedCount}개</small>}
            </details>
          </>
        ) : <p>{answer}</p>}
      </div>

      <SequenceAxis results={results} activeId={activeId} onOpen={onOpen} />

      <div className="seq-tl-head">
        <h4>행동 타임라인</h4>
        <span><Icon>south</Icon>시간순</span>
      </div>
      <ol className="seq-steps">
        {results.map((result, index) => {
          const frames = result.stepFrames ?? [];
          const firstTimestamp = frames[0]?.timestamp ?? 0;

          const gap = index > 0 ? resultGapSeconds(results[index - 1], result) : null;

          return (
            <Fragment key={result.id}>
            {gap !== null && (
              <li className="seq-gap" aria-hidden="true">
                <span>시간 차이 <b>{formatGap(gap)}</b></span>
              </li>
            )}
            <li className={result.id === activeId ? "seq-step active" : "seq-step"}>
              <span className="seq-no">{stepLetter(index)}</span>
              <button className="seq-card" type="button" onClick={() => onOpen(result)} aria-label={`${index + 1}단계 구간 재생`}>
                <div
                  className="seq-hero"
                  style={result.thumbnailUrl ? { backgroundImage: `url(${result.thumbnailUrl})` } : { background: gradients[result.thumb] }}
                >
                  <span className="seq-hero-play"><Icon filled>play_arrow</Icon></span>
                </div>
                <div className="seq-info">
                  <strong>{result.summary || result.note}</strong>
                  <span className="seq-time">
                    <Icon>schedule</Icon>
                    {[result.dateLabel, result.clockTime || result.time].filter(Boolean).join(" · ")}
                    {(result.mergedCount ?? 1) > 1 && <em className="seq-merged">비슷한 장면 {result.mergedCount}개 이어짐</em>}
                  </span>
                  {frames.length > 1 && (
                    <div className="seq-frames" aria-label="구간 프레임">
                      {frames.map((frame, frameIndex) => (
                        <figure key={frame.url}>
                          <div style={{ backgroundImage: `url(${frame.url})` }} />
                          <figcaption>{frameIndex === 0 ? "시작" : `+${Math.round(frame.timestamp - firstTimestamp)}초`}</figcaption>
                        </figure>
                      ))}
                    </div>
                  )}
                  <span className="seq-play-link"><Icon filled>play_circle</Icon>영상 구간 재생</span>
                </div>
              </button>
            </li>
            </Fragment>
          );
        })}
      </ol>
    </section>
  );
}

function SequenceNowCard({ result, index, total }: { result: SearchResult; index: number; total: number }) {
  const frames = result.stepFrames ?? [];
  const firstTimestamp = frames[0]?.timestamp ?? 0;

  return (
    <div className="seq-now">
      <div className="seq-now-main">
        <span className="seq-now-step">{index + 1} / {total}단계</span>
        <strong>{result.summary || result.note}</strong>
        <span className="seq-time">
          <Icon>schedule</Icon>
          {[result.dateLabel, result.clockTime || result.time].filter(Boolean).join(" · ")}
          {(result.mergedCount ?? 1) > 1 && <em className="seq-merged">비슷한 장면 {result.mergedCount}개 이어짐</em>}
        </span>
      </div>
      {frames.length > 1 && (
        <div className="seq-frames">
          {frames.map((frame, frameIndex) => (
            <figure key={frame.url}>
              <div style={{ backgroundImage: `url(${frame.url})` }} />
              <figcaption>{frameIndex === 0 ? "시작" : `+${Math.round(frame.timestamp - firstTimestamp)}초`}</figcaption>
            </figure>
          ))}
        </div>
      )}
    </div>
  );
}

function SequenceSide({
  results,
  activeId,
  question,
  answer,
  onSelect,
}: {
  results: SearchResult[];
  activeId: string;
  question: string;
  answer: string;
  onSelect: (result: SearchResult) => void;
}) {
  return (
    <aside className="side-panel seq-side">
      <div className="seq-side-head">
        <strong>행동 타임라인</strong>
        <span>{results.length}단계 · 시간순</span>
      </div>
      <ol className="seq-side-list">
        {results.map((result, index) => (
          <li key={result.id}>
            <button className={result.id === activeId ? "seq-side-item active" : "seq-side-item"} type="button" onClick={() => onSelect(result)}>
              <span className="seq-side-no">{index + 1}</span>
              <div
                className="seq-side-thumb"
                style={result.thumbnailUrl ? { backgroundImage: `url(${result.thumbnailUrl})` } : { background: gradients[result.thumb] }}
              />
              <span className="seq-side-text">
                <strong>{result.summary || result.note}</strong>
                <small>{result.clockTime || result.time}{(result.mergedCount ?? 1) > 1 ? ` · 비슷한 장면 ${result.mergedCount}개` : ""}</small>
              </span>
            </button>
          </li>
        ))}
      </ol>
      <details className="seq-side-summary">
        <summary><Icon filled>auto_awesome</Icon>AI 요약 보기</summary>
        {question && <small>질문 · {question}</small>}
        <p>{answer}</p>
      </details>
    </aside>
  );
}

function Timeline({
  activeResult,
  results,
  onSelect,
}: {
  activeResult: SearchResult;
  results: SearchResult[];
  onSelect: (result: SearchResult) => void;
}) {
  const sameVideoResults = results.filter((result) => {
    if (activeResult.videoId && result.videoId) return result.videoId === activeResult.videoId;
    if (activeResult.videoUrl && result.videoUrl) return result.videoUrl === activeResult.videoUrl;
    return true;
  });

  const maxResultSecond = Math.max(
    60,
    ...sameVideoResults.map((result) => result.timelineSeconds ?? result.playbackStartSeconds ?? result.startSeconds ?? 0),
    activeResult.timelineSeconds ?? activeResult.playbackStartSeconds ?? activeResult.startSeconds ?? 0,
  );
  const timelineDuration = Math.ceil(maxResultSecond / 15) * 15;
  const tickStep = timelineDuration <= 60 ? 15 : timelineDuration <= 180 ? 30 : 60;
  const ticks = Array.from(
    { length: Math.floor(timelineDuration / tickStep) + 1 },
    (_, index) => index * tickStep,
  );

  const timelinePercent = (result: SearchResult) => {
    const second = result.timelineSeconds ?? result.playbackStartSeconds ?? result.startSeconds ?? 0;
    return Math.min(100, Math.max(0, (second / timelineDuration) * 100));
  };

  return (
    <div className="timeline-card">
      <p><Icon>timeline</Icon>발견된 장면 위치 · 같은 영상 기준</p>
      <div className="timeline">
        {sameVideoResults.map((result) => (
          <button
            type="button"
            className={result.id === activeResult.id ? "timeline-marker active" : "timeline-marker"}
            key={result.id}
            onClick={() => onSelect(result)}
            style={{ left: `${timelinePercent(result)}%` }}
            title={result.displayDateTime || result.time}
            aria-label={`${result.displayDateTime || result.time} 장면으로 이동`}
          />
        ))}
        <span className="playhead" style={{ left: `${timelinePercent(activeResult)}%` }} />
      </div>
      <div className="timeline-labels">
        {ticks.map((tick) => (
          <span key={tick}>{formatSeconds(tick)}</span>
        ))}
      </div>
    </div>
  );
}
