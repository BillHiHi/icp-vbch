"use client";

import { useId, useRef, useState, type ChangeEvent, type DragEvent } from "react";

interface AudioUploaderProps {
  onUploadSuccess: (file: File) => Promise<void>;
  isLoading: boolean;
  errorMessage: string | null;
}

const SUPPORTED_EXTENSIONS = [".wav", ".mp3", ".m4a"];

export default function AudioUploader({
  onUploadSuccess,
  isLoading,
  errorMessage,
}: AudioUploaderProps) {
  const fileInputId = useId();
  const [isDragOver, setIsDragOver] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [localError, setLocalError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const validateFile = (file: File): boolean => {
    const lowerName = file.name.toLowerCase();
    const isSupported = SUPPORTED_EXTENSIONS.some((ext) =>
      lowerName.endsWith(ext),
    );
    if (!isSupported) {
      setLocalError("Chỉ chấp nhận các định dạng file âm thanh: .wav, .mp3, .m4a");
      return false;
    }
    setLocalError(null);
    return true;
  };

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file && validateFile(file)) {
      setSelectedFile(file);
    }
    e.target.value = "";
  };

  const handleDragEnter = (e: DragEvent<HTMLLabelElement>) => {
    e.preventDefault();
    e.stopPropagation();
    if (!isLoading) {
      setIsDragOver(true);
    }
  };

  const handleDragOver = (e: DragEvent<HTMLLabelElement>) => {
    e.preventDefault();
    e.stopPropagation();
    e.dataTransfer.dropEffect = isLoading ? "none" : "copy";
    if (!isLoading && !isDragOver) {
      setIsDragOver(true);
    }
  };

  const handleDragLeave = (e: DragEvent<HTMLLabelElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragOver(false);
  };

  const handleDrop = (e: DragEvent<HTMLLabelElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragOver(false);
    if (isLoading) return;

    const file = e.dataTransfer.files?.[0];
    if (file && validateFile(file)) {
      setSelectedFile(file);
    }
  };

  const handleClearFile = () => {
    setSelectedFile(null);
    setLocalError(null);
    if (inputRef.current) {
      inputRef.current.value = "";
    }
  };

  const handleStartUpload = async () => {
    if (!selectedFile || isLoading) return;
    await onUploadSuccess(selectedFile);
  };

  return (
    <div className="w-full max-w-2xl mx-auto p-6 bg-white dark:bg-zinc-900 rounded-2xl shadow-sm border border-zinc-200 dark:border-zinc-800">
      <div className="text-center mb-6">
        <h2 className="text-2xl font-bold text-zinc-900 dark:text-zinc-50">
          Tải lên file ghi âm cuộc họp
        </h2>
        <p className="mt-2 text-sm text-zinc-500 dark:text-zinc-400">
          Hệ thống hỗ trợ file .wav, .mp3, .m4a và tự động chuyển đổi sang chuẩn
          16kHz mono.
        </p>
      </div>

      <label
        htmlFor={fileInputId}
        onDragEnter={handleDragEnter}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={`relative flex flex-col items-center justify-center p-8 border-2 border-dashed rounded-xl cursor-pointer transition-colors ${
          isDragOver
            ? "border-blue-500 bg-blue-50/50 dark:bg-blue-950/20"
            : "border-zinc-300 dark:border-zinc-700 hover:border-zinc-400 dark:hover:border-zinc-600 bg-zinc-50/50 dark:bg-zinc-800/40"
        }`}
      >
        <input
          id={fileInputId}
          ref={inputRef}
          type="file"
          accept=".wav,.mp3,.m4a,audio/wav,audio/mpeg,audio/mp4,audio/x-m4a"
          onChange={handleFileChange}
          className="sr-only"
          disabled={isLoading}
        />

        <div className="flex h-12 w-12 items-center justify-center rounded-full bg-blue-100 text-blue-600 dark:bg-blue-900/50 dark:text-blue-300 mb-3">
          <svg
            className="w-6 h-6"
            fill="none"
            stroke="currentColor"
            viewBox="0 0 24 24"
            aria-hidden="true"
          >
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={2}
              d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12"
            />
          </svg>
        </div>

        <p className="text-sm font-medium text-zinc-700 dark:text-zinc-300">
          Kéo thả file vào đây hoặc{" "}
          <span className="text-blue-600 dark:text-blue-400 underline">
            chọn từ máy tính
          </span>
        </p>
        <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-1">
          Hỗ trợ .wav, .mp3, .m4a (tối đa 200MB)
        </p>
      </label>

      {selectedFile && (
        <div className="mt-4 p-3 bg-zinc-100 dark:bg-zinc-800 rounded-lg flex items-center justify-between text-sm">
          <div className="flex items-center space-x-2 truncate">
            <span className="font-semibold text-zinc-800 dark:text-zinc-200 truncate">
              {selectedFile.name}
            </span>
            <span className="text-xs text-zinc-500">
              ({(selectedFile.size / (1024 * 1024)).toFixed(2)} MB)
            </span>
          </div>
          <button
            type="button"
            onClick={handleClearFile}
            disabled={isLoading}
            className="text-xs text-red-500 hover:text-red-700 ml-2 cursor-pointer"
          >
            Bỏ chọn
          </button>
        </div>
      )}

      {(localError || errorMessage) && (
        <div className="mt-4 p-3 bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-800 rounded-lg text-sm text-red-600 dark:text-red-400">
          {localError || errorMessage}
        </div>
      )}

      <button
        type="button"
        onClick={handleStartUpload}
        disabled={!selectedFile || isLoading}
        className="w-full mt-6 py-2.5 px-4 bg-blue-600 hover:bg-blue-700 disabled:bg-zinc-300 dark:disabled:bg-zinc-700 text-white font-medium rounded-xl shadow-sm transition-all flex items-center justify-center cursor-pointer disabled:cursor-not-allowed"
      >
        {isLoading ? (
          <span className="inline-flex items-center gap-2">
            <svg
              className="animate-spin h-4 w-4 text-white"
              viewBox="0 0 24 24"
              fill="none"
            >
              <circle
                className="opacity-25"
                cx="12"
                cy="12"
                r="10"
                stroke="currentColor"
                strokeWidth="4"
              />
              <path
                className="opacity-75"
                fill="currentColor"
                d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"
              />
            </svg>
            Đang tải lên và xử lý âm thanh...
          </span>
        ) : (
          "Bắt đầu chuyển ngữ & tạo biên bản"
        )}
      </button>
    </div>
  );
}
