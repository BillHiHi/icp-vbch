"use client";

import { useRef, useState } from "react";
import AudioUploader from "@/components/meeting/AudioUploader";
import TranscriptColumn from "@/components/meeting/TranscriptColumn";
import SummaryColumn from "@/components/meeting/SummaryColumn";
import {
  resolveAudioUrl,
  updateMeetingSegment,
  uploadMeetingAudio,
} from "@/lib/api/meetings";
import type { MeetingUploadResponse, TranscriptSegment } from "@/types/meeting";

export default function MeetingWorkspace() {
  const [meetingData, setMeetingData] = useState<MeetingUploadResponse | null>(
    null,
  );
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [currentTime, setCurrentTime] = useState(0);

  const audioRef = useRef<HTMLAudioElement | null>(null);

  const handleUpload = async (file: File) => {
    setIsLoading(true);
    setErrorMessage(null);
    try {
      const data = await uploadMeetingAudio(file);
      setMeetingData(data);
      setCurrentTime(0);
    } catch (err: unknown) {
      if (err instanceof Error) {
        setErrorMessage(err.message);
      } else {
        setErrorMessage("Đã xảy ra lỗi không xác định khi upload.");
      }
    } finally {
      setIsLoading(false);
    }
  };

  const handleSeek = (seconds: number) => {
    if (audioRef.current) {
      audioRef.current.currentTime = seconds;
      audioRef.current.play().catch(() => {
        // Autoplay policy might block play until user interacts
      });
      setCurrentTime(seconds);
    }
  };

  const handleTimeUpdate = () => {
    if (audioRef.current) {
      setCurrentTime(audioRef.current.currentTime);
    }
  };

  const handleReset = () => {
    setMeetingData(null);
    setCurrentTime(0);
    setErrorMessage(null);
  };

  const handleSaveSegment = async (
    segment: TranscriptSegment,
    correctedText: string,
  ) => {
    if (!meetingData) return;

    await updateMeetingSegment(meetingData.meeting_id, segment.id, {
      original_text: segment.text,
      corrected_text: correctedText,
      speaker_id: segment.speaker,
      audio_chunk_path: meetingData.audio_url,
    });

    const updatedWords = correctedText.split(/\s+/).map((word) => ({
      word,
      start: segment.start,
      end: segment.end,
      confidence: 1,
    }));

    setMeetingData({
      ...meetingData,
      segments: meetingData.segments.map((item) =>
        item.id === segment.id
          ? { ...item, text: correctedText, words: updatedWords }
          : item,
      ),
    });
  };

  return (
    <div className="w-full flex-1 flex flex-col p-4 md:p-6 max-w-7xl mx-auto">
      {/* Top Navbar / Header */}
      <header className="flex items-center justify-between pb-4 mb-4 border-b border-zinc-200 dark:border-zinc-800">
        <div>
          <h1 className="text-xl md:text-2xl font-bold text-zinc-900 dark:text-zinc-50">
            Hệ thống Tạo Biên Bản Cuộc Họp Tự Động
          </h1>
          <p className="text-xs md:text-sm text-zinc-500 dark:text-zinc-400">
            Chuyển âm thanh cuộc họp thành văn bản đồng bộ và trích xuất biên bản
            thông minh.
          </p>
        </div>
        {meetingData && (
          <button
            type="button"
            onClick={handleReset}
            className="px-3.5 py-1.5 text-xs font-medium rounded-lg bg-zinc-100 hover:bg-zinc-200 dark:bg-zinc-800 dark:hover:bg-zinc-700 text-zinc-700 dark:text-zinc-300 transition-colors cursor-pointer"
          >
            Tải lên cuộc họp khác
          </button>
        )}
      </header>

      {/* Main Content Area */}
      {!meetingData ? (
        <div className="flex-1 flex items-center justify-center py-12">
          <AudioUploader
            onUploadSuccess={handleUpload}
            isLoading={isLoading}
            errorMessage={errorMessage}
          />
        </div>
      ) : (
        <div className="flex-1 grid grid-cols-1 lg:grid-cols-2 gap-6 min-h-[600px] h-[calc(100vh-160px)]">
          {/* Cột trái: Trình phát audio + Transcript timeline */}
          <TranscriptColumn
            audioUrl={resolveAudioUrl(meetingData.audio_url)}
            duration={meetingData.duration}
            segments={meetingData.segments}
            currentTime={currentTime}
            onSeek={handleSeek}
            audioRef={audioRef}
            onTimeUpdate={handleTimeUpdate}
            onSaveSegment={handleSaveSegment}
          />

          {/* Cột phải: Panel biên bản tóm tắt */}
          <SummaryColumn summary={meetingData.summary} />
        </div>
      )}
    </div>
  );
}
