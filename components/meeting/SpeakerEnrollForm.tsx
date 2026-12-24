"use client";

import { useState, type ChangeEvent, type FormEvent } from "react";
import { enrollSpeaker } from "@/lib/api/meetings";
import type { DialectRegion, SpeakerEnrollResponse } from "@/types/meeting";

const REGION_OPTIONS: ReadonlyArray<{ value: DialectRegion; label: string }> = [
  { value: "quang_ngai", label: "Quảng Ngãi" },
  { value: "central_other", label: "Miền Trung (khác)" },
  { value: "north", label: "Miền Bắc" },
  { value: "south", label: "Miền Nam" },
];

export default function SpeakerEnrollForm() {
  const [fullName, setFullName] = useState("");
  const [department, setDepartment] = useState("");
  const [defaultRegion, setDefaultRegion] = useState<DialectRegion>("quang_ngai");
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [enrolledResult, setEnrolledResult] =
    useState<SpeakerEnrollResponse | null>(null);

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0] ?? null;
    setAudioFile(file);
  };

  const handleSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (!audioFile || !fullName.trim() || isSubmitting) return;

    setIsSubmitting(true);
    setErrorMessage(null);
    setEnrolledResult(null);

    try {
      const result = await enrollSpeaker({
        full_name: fullName.trim(),
        department: department.trim(),
        default_region: defaultRegion,
        file: audioFile,
      });
      setEnrolledResult(result);
      setFullName("");
      setDepartment("");
      setAudioFile(null);
    } catch (err: unknown) {
      if (err instanceof Error) {
        setErrorMessage(err.message);
      } else {
        setErrorMessage("Không thể đăng ký giọng nói. Vui lòng thử lại.");
      }
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <form
      onSubmit={handleSubmit}
      className="w-full max-w-xl mx-auto p-6 bg-white dark:bg-zinc-900 rounded-2xl border border-zinc-200 dark:border-zinc-800 shadow-sm space-y-4"
    >
      <div>
        <h3 className="text-lg font-bold text-zinc-900 dark:text-zinc-50">
          Đăng ký giọng nói nhân sự (Speaker Enrollment)
        </h3>
        <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-1">
          Trích xuất voiceprint 192 chiều và lưu vào pgvector để tự động nhận
          diện tên người nói trong cuộc họp.
        </p>
      </div>

      <div>
        <label className="block text-xs font-medium text-zinc-700 dark:text-zinc-300 mb-1">
          Họ và tên *
        </label>
        <input
          type="text"
          required
          value={fullName}
          onChange={(e) => setFullName(e.target.value)}
          placeholder="Ví dụ: Nguyễn Văn A"
          className="w-full rounded-lg border border-zinc-300 dark:border-zinc-700 bg-white dark:bg-zinc-950 px-3 py-2 text-sm text-zinc-900 dark:text-zinc-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
        />
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        <div>
          <label className="block text-xs font-medium text-zinc-700 dark:text-zinc-300 mb-1">
            Phòng ban / Phân xưởng
          </label>
          <input
            type="text"
            value={department}
            onChange={(e) => setDepartment(e.target.value)}
            placeholder="Ví dụ: Phân xưởng RFCC"
            className="w-full rounded-lg border border-zinc-300 dark:border-zinc-700 bg-white dark:bg-zinc-950 px-3 py-2 text-sm text-zinc-900 dark:text-zinc-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
          />
        </div>

        <div>
          <label className="block text-xs font-medium text-zinc-700 dark:text-zinc-300 mb-1">
            Vùng giọng mặc định
          </label>
          <select
            value={defaultRegion}
            onChange={(e) =>
              setDefaultRegion(e.target.value as DialectRegion)
            }
            className="w-full rounded-lg border border-zinc-300 dark:border-zinc-700 bg-white dark:bg-zinc-950 px-3 py-2 text-sm text-zinc-900 dark:text-zinc-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            {REGION_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div>
        <label className="block text-xs font-medium text-zinc-700 dark:text-zinc-300 mb-1">
          File audio mẫu (.wav, .mp3, .m4a) *
        </label>
        <input
          type="file"
          required
          accept=".wav,.mp3,.m4a"
          onChange={handleFileChange}
          className="block w-full text-xs text-zinc-600 dark:text-zinc-300 file:mr-3 file:py-2 file:px-3 file:rounded-lg file:border-0 file:text-xs file:font-medium file:bg-zinc-100 file:text-zinc-700 hover:file:bg-zinc-200 dark:file:bg-zinc-800 dark:file:text-zinc-200"
        />
      </div>

      {errorMessage && (
        <div className="p-3 rounded-lg bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-800 text-xs text-red-600 dark:text-red-400">
          {errorMessage}
        </div>
      )}

      {enrolledResult && (
        <div className="p-3 rounded-lg bg-emerald-50 dark:bg-emerald-950/40 border border-emerald-200 dark:border-emerald-800 text-xs text-emerald-700 dark:text-emerald-300">
          Đã đăng ký thành công <strong>{enrolledResult.full_name}</strong> (ID:{" "}
          <span className="font-mono">{enrolledResult.speaker_id}</span>, vector{" "}
          {enrolledResult.embedding_dim} chiều).
        </div>
      )}

      <button
        type="submit"
        disabled={!audioFile || !fullName.trim() || isSubmitting}
        className="w-full py-2.5 px-4 rounded-xl bg-blue-600 hover:bg-blue-700 disabled:bg-zinc-300 dark:disabled:bg-zinc-700 text-white text-sm font-medium transition-colors cursor-pointer disabled:cursor-not-allowed"
      >
        {isSubmitting ? "Đang trích xuất giọng nói..." : "Đăng ký người nói"}
      </button>
    </form>
  );
}
