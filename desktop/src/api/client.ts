export interface ServerConfig {
  baseUrl: string;
  token: string;
}

export interface GridMeta {
  path: string | null;
  shape: number[];
  data_type: string | null;
  min: number;
  max: number;
  spilled: boolean;
}

export interface TabMeta {
  id: string;
  title: string;
  kind: string;
  analysis_type: string | null;
  analysis_params: Record<string, unknown>;
  grids: Record<string, GridMeta>;
  scene: Record<string, any>;
  has_results: boolean;
  spilled: boolean;
}

export interface MemoryStatus {
  rss_mb: number;
  budget_mb: number;
  tab_count: number;
  spilled_tabs: number;
  grid_store: { grid_count: number; spilled_count: number; resident_mb: number };
}

export interface WorkspaceState {
  active_tab_id: string | null;
  tabs: TabMeta[];
  memory: MemoryStatus;
}

export interface MeshPayload {
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint32Array;
  scalars: Float32Array | null;
}

export function decodeBKMB(buffer: ArrayBuffer): MeshPayload {
  const dv = new DataView(buffer, 0, 20);
  const nVerts = dv.getUint32(8, true);
  const nIndices = dv.getUint32(12, true);
  const flags = dv.getUint32(16, true);
  let off = 20;
  const positions = new Float32Array(buffer, off, nVerts * 3);
  off += nVerts * 12;
  const normals = new Float32Array(buffer, off, nVerts * 3);
  off += nVerts * 12;
  const indices = new Uint32Array(buffer, off, nIndices);
  off += nIndices * 4;
  const scalars = flags & 1 ? new Float32Array(buffer, off, nVerts) : null;
  return { positions, normals, indices, scalars };
}

export class BaderKitClient {
  constructor(private config: ServerConfig) {}

  get token(): string {
    return this.config.token;
  }

  get baseUrl(): string {
    return this.config.baseUrl;
  }

  async request<T = any>(path: string, init: RequestInit = {}): Promise<T> {
    const headers: Record<string, string> = {
      Authorization: `Bearer ${this.config.token}`,
      ...((init.headers as Record<string, string>) || {}),
    };
    if (init.body && typeof init.body === "string" && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }
    const res = await fetch(`${this.config.baseUrl}${path}`, { ...init, headers });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ error: res.statusText }));
      throw new Error(err.error || res.statusText);
    }
    return res.json();
  }

  async fetchSurfaceMesh(tabId: string, iso: number, preview: boolean): Promise<MeshPayload> {
    const res = await fetch(
      `${this.config.baseUrl}/api/tabs/${tabId}/meshes/surface?iso=${iso}&preview=${preview ? 1 : 0}`,
      { headers: { Authorization: `Bearer ${this.config.token}` } }
    );
    if (!res.ok) throw new Error(`Mesh fetch failed: ${res.statusText}`);
    return decodeBKMB(await res.arrayBuffer());
  }

  subscribeEvents(onMessage: (ev: { type: string; data: any }) => void): EventSource {
    const es = new EventSource(
      `${this.config.baseUrl}/api/events?token=${encodeURIComponent(this.config.token)}`
    );
    es.onmessage = (e) => {
      try {
        onMessage(JSON.parse(e.data));
      } catch {
        // Ignore malformed SSE heartbeats
      }
    };
    return es;
  }
}

export async function resolveServerConfig(): Promise<ServerConfig> {
  const tauri = (window as any).__TAURI_INTERNALS__;
  if (tauri) {
    const { invoke } = await import("@tauri-apps/api/core");
    const cfg = await invoke<{ port: number; token: string }>("get_server_config");
    return { baseUrl: `http://127.0.0.1:${cfg.port}`, token: cfg.token };
  }
  const params = new URLSearchParams(window.location.search);
  const token = params.get("token") || sessionStorage.getItem("bk_token") || "";
  if (token) sessionStorage.setItem("bk_token", token);
  return { baseUrl: "", token };
}
