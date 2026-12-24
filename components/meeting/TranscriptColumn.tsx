"use client";

import { useId, useState, type RefObject } from "react";
import type {
  DialectRegion,
  TranscriptSegment,
  WordItem,
} from "@/types/meeting";

const REGION_LABELS: Record<DialectRegion, string> = {
  north: "Miền Bắc",
  south: "Miền Nam",
  central_other: "Miền Trung",
  quang_ngai: "Quảng Ngãi",
};

interface TranscriptColumnProps {
  audioUrl: string;
  duration: number;
  segments: TranscriptSegment[];
  currentTime: number;
  onSeek: (seconds: number) => void;
  audioRef: RefObject<HTMLAudioElement | null>;
  onTimeUpdate: () => void;
  onSaveSegment: (segment: TranscriptSegment, correctedText: string) => Promise<void>;
}

const CONFIDENCE_THRESHOLD = 0.75;

function formatTimestamp(seconds: number): string {
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  const mm = m.toString().padStart(2, "0");
  const ss = s.toString().padStart(2, "0");
  return `${mm}:${ss}`;
}

export default function TranscriptColumn({
  audioUrl,
  duration,
  segments,
  currentTime,
  onSeek,
  audioRef,
  onTimeUpdate,
  onSaveSegment,
}: TranscriptColumnProps) {
  const audioId = useId();
  const [editingSegmentId, setEditingSegmentId] = useState<string | null>(null);
  const [draftText, setDraftText] = useState("");
  const [isSaving, setIsSaving] = useState(false);

  const handleStartEdit = (segment: TranscriptSegment) => {
    setEditingSegmentId(segment.id);
    setDraftText(segment.text);
  };

  const handleCancelEdit = () => {
    setEditingSegmentId(null);
    setDraftText("");
  };

  const handleConfirmSave = async (segment: TranscriptSegment) => {
    const trimmed = draftText.trim();
    if (!trimmed || isSaving) return;
    setIsSaving(true);
    try {
      await onSaveSegment(segment, trimmed);
      setEditingSegmentId(null);
      setDraftText("");
    } finally {
      setIsSaving(false);
    }
  };

  return (
    <div className="flex flex-col h-full bg-white dark:bg-zinc-900 rounded-2xl border border-zinc-200 dark:border-zinc-800 shadow-sm overflow-hidden">
      {/* Audio Player Header */}
      <div className="p-4 border-b border-zinc-200 dark:border-zinc-800 bg-zinc-50/70 dark:bg-zinc-900/70 sticky top-0 z-10 backdrop-blur">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
            Trình phát âm thanh
          </span>
          <span className="text-xs text-zinc-600 dark:text-zinc-400 font-mono">
            {formatTimestamp(currentTime)} / {formatTimestamp(duration)}
          </span>
        </div>
        <audio
          id={audioId}
          ref={audioRef}
          src={audioUrl}
          controls
          onTimeUpdate={onTimeUpdate}
          className="w-full h-10 rounded-lg outline-none"
        />
        <div className="mt-2 flex items-center gap-2 text-xs text-zinc-500 dark:text-zinc-400">
          <span className="inline-block w-3 h-3 rounded bg-amber-200 border border-amber-300 dark:bg-amber-400/40 dark:border-amber-500" />
          <span>
            Từ có độ tin cậy thấp (&lt; {CONFIDENCE_THRESHOLD * 100}%) được tô
            vàng để thư ký kiểm tra.
          </span>
        </div>
      </div>

      {/* Transcript Segments List */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {segments.map((segment) => {
          const isActive =
            currentTime >= segment.start && currentTime < segment.end;
          const isEditing = editingSegmentId === segment.id;

          return (
            <div
              key={segment.id}
              onClick={() => {
                if (!isEditing) onSeek(segment.start);
              }}
              className={`p-3.5 rounded-xl border transition-all cursor-pointer text-left ${
                isActive
                  ? "bg-blue-50/60 dark:bg-blue-950/30 border-blue-400 dark:border-blue-600 shadow-sm"
                  : "bg-white dark:bg-zinc-900/50 border-zinc-200 dark:border-zinc-800 hover:border-zinc-300 dark:hover:border-zinc-700"
              }`}
            >
              {/* Speaker & Timestamp header */}
              <div className="flex items-center justify-between mb-2 gap-2">
                <div className="flex items-center gap-1.5 flex-wrap">
                  <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold bg-zinc-100 text-zinc-800 dark:bg-zinc-800 dark:text-zinc-200">
                    {segment.speaker_name ?? segment.speaker}
                  </span>
                  <span
                    title={`Độ tin cậy vùng miền: ${(segment.region_confidence * 100).toFixed(0)}%`}
                    className={`inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-medium ${
                      segment.region === "quang_ngai"
                        ? "bg-orange-100 text-orange-800 border border-orange-300 dark:bg-orange-950/60 dark:text-orange-300 dark:border-orange-700"
                        : "bg-zinc-100 text-zinc-600 border border-zinc-200 dark:bg-zinc-800/80 dark:text-zinc-400 dark:border-zinc-700"
                    }`}
                  >
                    • {REGION_LABELS[segment.region]}
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-xs font-mono text-zinc-400 dark:text-zinc-500">
                    [{formatTimestamp(segment.start)} -{" "}
                    {formatTimestamp(segment.end)}]
                  </span>
                  {!isEditing && (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleStartEdit(segment);
                      }}
                      className="text-xs px-2 py-0.5 rounded border border-zinc-200 dark:border-zinc-700 text-zinc-600 dark:text-zinc-300 hover:bg-zinc-100 dark:hover:bg-zinc-800"
                    >
                      Sửa
                    </button>
                  )}
                </div>
              </div>

              {isEditing ? (
                <div
                  className="space-y-2"
                  onClick={(e) => e.stopPropagation()}
                >
                  <textarea
                    value={draftText}
                    onChange={(e) => setDraftText(e.target.value)}
                    rows={3}
                    className="w-full rounded-lg border border-zinc-300 dark:border-zinc-700 bg-white dark:bg-zinc-950 p-2 text-sm text-zinc-900 dark:text-zinc-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
                  />
                  <div className="flex justify-end gap-2">
                    <button
                      type="button"
                      onClick={handleCancelEdit}
                      disabled={isSaving}
                      className="px-3 py-1 text-xs rounded-lg border border-zinc-300 dark:border-zinc-700 text-zinc-600 dark:text-zinc-300"
                    >
                      Hủy
                    </button>
                    <button
                      type="button"
                      onClick={() => handleConfirmSave(segment)}
                      disabled={isSaving}
                      className="px-3 py-1 text-xs rounded-lg bg-blue-600 hover:bg-blue-700 text-white font-medium disabled:opacity-50"
                    >
                      {isSaving ? "Đang lưu..." : "Lưu hiệu đính"}
                    </button>
                  </div>
                </div>
              ) : (
                <p className="text-sm leading-relaxed text-zinc-800 dark:text-zinc-200">
                  {segment.words.length > 0
                    ? segment.words.map((w: WordItem, idx: number) => {
                        const isLowConfidence =
                          w.confidence < CONFIDENCE_THRESHOLD;
                        return (
                          <span
                            key={`${segment.id}-w-${idx}`}
                            className={`inline-block mr-1 my-0.5 rounded px-1 transition-colors ${
                              isLowConfidence
                                ? "bg-amber-200/90 text-amber-950 font-medium dark:bg-amber-400/40 dark:text-amber-200 border border-amber-300 dark:border-amber-600 cursor-help"
                                : ""
                            }`}
                            title={
                              isLowConfidence
                                ? `Độ tin cậy: ${(w.confidence * 100).toFixed(0)}%`
                                : undefined
                            }
                          >
                            {w.word}
                          </span>
                        );
                      })
                    : segment.text}
                </p>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
