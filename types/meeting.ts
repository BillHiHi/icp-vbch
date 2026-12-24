export type DialectRegion =
  | "north"
  | "south"
  | "central_other"
  | "quang_ngai";

export interface WordItem {
  word: string;
  start: number;
  end: number;
  confidence: number;
}

export interface TranscriptSegment {
  id: string;
  speaker: string;
  speaker_name?: string;
  region: DialectRegion;
  region_confidence: number;
  start: number;
  end: number;
  text: string;
  words: WordItem[];
}

export interface ActionItem {
  task: string;
  owner: string;
  deadline: string;
}

export interface MeetingSummary {
  main_points: string[];
  decisions: string[];
  action_items: ActionItem[];
}

export interface MeetingUploadResponse {
  meeting_id: string;
  audio_url: string;
  duration: number;
  segments: TranscriptSegment[];
  summary: MeetingSummary;
}

export interface SegmentUpdateRequest {
  original_text: string;
  corrected_text: string;
  speaker_id: string;
  audio_chunk_path?: string;
  approve_and_index?: boolean;
  approved_minutes_text?: string | null;
}

export interface SegmentUpdateResponse {
  meeting_id: string;
  segment_id: string;
  feedback_id: number;
  corrected_text: string;
  rag_indexed: boolean;
}

export interface SpeakerEnrollResponse {
  speaker_id: string;
  full_name: string;
  department: string;
  default_region: DialectRegion;
  embedding_dim: number;
}
