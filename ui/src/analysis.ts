import type { Config, Crossing } from "./types";
import type { Stage } from "./engine";
import tracks from "./sample/tracks.json";
import events from "./sample/events.json";
import metrics from "./sample/metrics.json";

export type Box = {
  box: number[];
  label: string;
  id: number;
  score: number;
  direction: string | null;
};
export type ReportMetrics = {
  source: {
    width: number;
    height: number;
    fps?: number;
    sampling_fps?: number;
  };
  frames_processed: number;
  processing_s: number;
  processing_fps?: number;
  detector_p50_ms?: number;
  detector_p95_ms?: number;
  inference_s?: number;
  inference_p50_ms?: number;
  inference_p95_ms?: number;
  track_ids: number;
  crossing_tracks: number;
  left_to_right: number;
  right_to_left: number;
  backend?: string;
  warmup_ms?: number;
  output?: string;
  initialization_s?: number;
};
export type Review = {
  key: string;
  kind: "sample" | "live" | "reference";
  events: Crossing[];
  metrics: ReportMetrics;
  frames?: Box[][];
  api?: string;
  video?: string;
};
export function sampleReview(video: string, reference = false): Review {
  return {
    key: reference ? "reference" : "sample",
    kind: reference ? "reference" : "sample",
    metrics,
    events,
    frames: reference ? undefined : tracks,
    video,
  };
}
export type Workspace = {
  mode: "server" | "browser" | "local";
  health: string;
  storage: string;
  config: Config;
  change: (c: Config) => void;
  video: React.RefObject<HTMLVideoElement | null>;
  src: string;
  name: string;
  sample: boolean;
  result?: Review;
  progress?: Stage;
  error: string;
  run: () => void;
  reset: () => void;
  saved: () => void;
  history?: () => void;
  upload?: () => void;
  background?: () => void;
  cancel?: () => void;
  edit: () => void;
  annotate?: () => void;
  annotation?: React.ReactNode;
  exitAnnotation?: () => void;
};
export const jsonLink = (data: unknown) =>
  "data:application/json;charset=utf-8," +
  encodeURIComponent(JSON.stringify(data, null, 2));
