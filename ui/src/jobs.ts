import { api, type Run } from "./types";

export const active = (status: string) =>
  ["uploading", "pending", "queued", "retrying", "processing"].includes(status);

// A proxy may reject WebSocket upgrades. Resume from the durable REST snapshot.
function stream(
  url: string,
  progress: (row: Run) => void,
  signal: AbortSignal,
) {
  return new Promise<Run | undefined>((resolve) => {
    const socket = new WebSocket(
      new URL(url + "/progress", location.href).href.replace(/^http/, "ws"),
    );
    const stop = () => {
      socket.close();
      resolve(undefined);
    };
    let timer = window.setTimeout(stop, 15000);
    signal.addEventListener("abort", stop, { once: true });
    socket.onmessage = (e) => {
      window.clearTimeout(timer);
      const row: Run = JSON.parse(e.data);
      if (active(row.status)) {
        progress(row);
        timer = window.setTimeout(stop, 15000);
      } else {
        resolve(row);
        socket.close();
      }
    };
    socket.onclose = () => {
      window.clearTimeout(timer);
      signal.removeEventListener("abort", stop);
      resolve(undefined);
    };
  });
}

export async function monitor(
  id: string,
  queue: boolean,
  interval: number,
  progress: (row: Run) => void,
  signal: AbortSignal,
) {
  const url = "/api/runs/" + id;
  if (queue) {
    const row = await stream(url, progress, signal);
    if (row) return row;
  }
  while (true) {
    signal.throwIfAborted();
    const row: Run = await api(url, { signal });
    if (!active(row.status)) return row;
    progress(row);
    await new Promise((resolve) => setTimeout(resolve, interval));
  }
}
