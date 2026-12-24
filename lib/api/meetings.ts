import type {
  DialectRegion,
  MeetingUploadResponse,
  SegmentUpdateRequest,
  SegmentUpdateResponse,
  SpeakerEnrollResponse,
} from "@/types/meeting";

const DEFAULT_API_BASE_URL = "http://localhost:8000";

export function getApiBaseUrl(): string {
  const configured = process.env.NEXT_PUBLIC_API_BASE_URL?.trim();
  if (configured && configured.length > 0) {
    return configured.replace(/\/+$/, "");
  }
  return DEFAULT_API_BASE_URL;
}

export function resolveAudioUrl(audioUrl: string): string {
  if (/^https?:\/\//i.test(audioUrl)) {
    return audioUrl;
  }
  const normalizedPath = audioUrl.startsWith("/") ? audioUrl : `/${audioUrl}`;
  return `${getApiBaseUrl()}${normalizedPath}`;
}

interface ApiErrorPayload {
  detail?: string;
}

export async function uploadMeetingAudio(
  file: File,
): Promise<MeetingUploadResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${getApiBaseUrl()}/meetings/upload`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    let message = `Upload failed with status ${response.status}`;
    try {
      const errorData = (await response.json()) as ApiErrorPayload;
      if (typeof errorData.detail === "string" && errorData.detail.length > 0) {
        message = errorData.detail;
      }
    } catch {
      // Ignore JSON parse error and keep status message.
    }
    throw new Error(message);
  }

  const data = (await response.json()) as MeetingUploadResponse;
  return data;
}

export async function updateMeetingSegment(
  meetingId: string,
  segmentId: string,
  payload: SegmentUpdateRequest,
): Promise<SegmentUpdateResponse> {
  const response = await fetch(
    `${getApiBaseUrl()}/meetings/${encodeURIComponent(meetingId)}/segments/${encodeURIComponent(segmentId)}`,
    {
      method: "PATCH",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    },
  );

  if (!response.ok) {
    let message = `Update failed with status ${response.status}`;
    try {
      const errorData = (await response.json()) as ApiErrorPayload;
      if (typeof errorData.detail === "string" && errorData.detail.length > 0) {
        message = errorData.detail;
      }
    } catch {
      // Ignore JSON parse error and keep status message.
    }
    throw new Error(message);
  }

  return (await response.json()) as SegmentUpdateResponse;
}

export interface EnrollSpeakerPayload {
  full_name: string;
  department: string;
  default_region: DialectRegion;
  file: File;
}

export async function enrollSpeaker(
  payload: EnrollSpeakerPayload,
): Promise<SpeakerEnrollResponse> {
  const formData = new FormData();
  formData.append("full_name", payload.full_name);
  formData.append("department", payload.department);
  formData.append("default_region", payload.default_region);
  formData.append("file", payload.file);

  const response = await fetch(`${getApiBaseUrl()}/speakers/enroll`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    let message = `Enroll failed with status ${response.status}`;
    try {
      const errorData = (await response.json()) as ApiErrorPayload;
      if (typeof errorData.detail === "string" && errorData.detail.length > 0) {
        message = errorData.detail;
      }
    } catch {
      // Ignore JSON parse error and keep status message.
    }
    throw new Error(message);
  }

  return (await response.json()) as SpeakerEnrollResponse;
}
