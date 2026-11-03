import type { FileLocation } from "@ahoge/genai/protocol";

export function formatBytes(bytes: number): string {
  const units = ["B", "KB", "MB", "GB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) (value /= 1024), unit++;
  return `${value.toFixed(unit && value < 10 ? 1 : 0)} ${units[unit]}`;
}

export function formatLocation(location: FileLocation): string {
  if (location.type === "app") return `app directory/${location.path}`;
  return location.path ? `picked folder/${location.path}` : "picked file or folder";
}
