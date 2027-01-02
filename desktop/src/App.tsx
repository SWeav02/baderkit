import { useEffect, useState } from "react";
import { BaderKitClient, MeshPayload, WorkspaceState, resolveServerConfig } from "./api/client";
import { TabBar } from "./components/TabBar";
import { Viewport3D } from "./components/Viewport3D";

export default function App() {
  const [client, setClient] = useState<BaderKitClient | null>(null);
  const [workspace, setWorkspace] = useState<WorkspaceState>({
    active_tab_id: null,
    tabs: [],
    memory: { rss_mb: 0, budget_mb: 1536, tab_count: 0, spilled_tabs: 0, grid_store: { grid_count: 0, spilled_count: 0, resident_mb: 0 } },
  });
  const [geometry, setGeometry] = useState<any | null>(null);
  const [mesh, setMesh] = useState<MeshPayload | null>(null);
  const [tables, setTables] = useState<Record<string, any[]>>({});
  const [iso, setIso] = useState(0.5);
  const [isoColor, setIsoColor] = useState("#ba8e23");
  const [isoOpacity, setIsoOpacity] = useState(0.85);
  const [showLattice, setShowLattice] = useState(true);
  const [analysisType, setAnalysisType] = useState("bader");
  const [method, setMethod] = useState("neargrid-weight");
  const [status, setStatus] = useState("Ready");
  const [jobLabel, setJobLabel] = useState("Idle");
  const [camPreset, setCamPreset] = useState<{ h: number; k: number; l: number; nonce: number } | null>(null);

  useEffect(() => {
    resolveServerConfig().then((cfg) => {
      const c = new BaderKitClient(cfg);
      setClient(c);
      c.request<WorkspaceState>("/api/tabs").then(setWorkspace).catch((e) => setStatus(e.message));
      const es = c.subscribeEvents((ev) => {
        if (ev.type === "job") {
          const j = ev.data;
          setJobLabel(`${j.kind}: ${j.status} (${Math.round((j.progress || 0) * 100)}%)`);
          setStatus(j.message || j.status);
          if (j.status === "completed") {
            c.request<WorkspaceState>("/api/tabs").then(setWorkspace);
          }
        }
      });
      return () => es.close();
    });
  }, []);

  const activeTab = workspace.tabs.find((t) => t.id === workspace.active_tab_id) || null;

  useEffect(() => {
    if (!client || !activeTab) return;
    const refMeta = activeTab.grids.reference_grid || Object.values(activeTab.grids)[0];
    const startIso = activeTab.scene?.surfaces?.[0]?.iso_value ?? (refMeta ? refMeta.min + 0.25 * (refMeta.max - refMeta.min) : 0.5);
    setIso(startIso);
    client.request(`/api/tabs/${activeTab.id}/geometry/atoms`).then(setGeometry).catch((e) => setStatus(e.message));
    client.fetchSurfaceMesh(activeTab.id, startIso, false).then(setMesh).catch((e) => setStatus(e.message));
    client.request(`/api/tabs/${activeTab.id}/results`).then((r) => setTables(r.tables || {})).catch(() => {});
  }, [client, activeTab?.id]);

  async function openGrid() {
    if (!client) return;
    const path = window.prompt("Path to CHGCAR / Cube / XSF / HDF5 / Elk file:");
    if (!path) return;
    const ref = window.prompt("Optional reference file (e.g. ELFCAR), leave blank for none:") || null;
    const res = await client.request("/api/tabs/open", {
      method: "POST",
      body: JSON.stringify({ charge_path: path, reference_path: ref }),
    });
    setWorkspace(res.workspace);
  }

  async function runAnalysis() {
    if (!client || !activeTab) return;
    const params: Record<string, unknown> = analysisType === "bader" ? { method } : {};
    await client.request(`/api/tabs/${activeTab.id}/analyze`, {
      method: "POST",
      body: JSON.stringify({ analysis_type: analysisType, params }),
    });
  }

  const refMeta = activeTab?.grids.reference_grid || (activeTab ? Object.values(activeTab.grids)[0] : null);

  return (
    <div className="grid grid-rows-[40px_38px_1fr_26px] h-screen bg-[#0f1117] text-[#e8ecf4]">
      <header className="flex items-center gap-2 px-3 bg-[#161a23] border-b border-[#2a3142]">
        <div className="font-bold mr-3 flex items-center gap-2">
          <span className="w-2.5 h-2.5 rounded-full bg-gradient-to-br from-[#7c5cff] to-[#5b8cff]" />
          BaderKit Studio
        </div>
        <button onClick={openGrid} className="px-2.5 py-1 text-xs rounded bg-[#1e2330] border border-[#2a3142] hover:border-[#7c5cff]">+ Open Grid</button>
        <button
          onClick={async () => {
            if (!client) return;
            const fn = window.prompt("Save .bkit session path:", "session.bkit");
            if (fn) await client.request("/api/workspace/save", { method: "POST", body: JSON.stringify({ filename: fn }) });
          }}
          className="px-2.5 py-1 text-xs rounded bg-[#1e2330] border border-[#2a3142]"
        >
          Save .bkit
        </button>
        <button
          onClick={async () => {
            if (!client) return;
            const fn = window.prompt("Load .bkit session path:", "session.bkit");
            if (fn) {
              const r = await client.request("/api/workspace/load", { method: "POST", body: JSON.stringify({ filename: fn }) });
              setWorkspace(r.workspace);
            }
          }}
          className="px-2.5 py-1 text-xs rounded bg-[#1e2330] border border-[#2a3142]"
        >
          Load .bkit
        </button>
        <div className="flex-1" />
        <span className="px-2 py-0.5 text-[11px] rounded-full bg-[#1e2330] border border-[#2a3142] text-[#8b95ab]">{jobLabel}</span>
        <span className="px-2 py-0.5 text-[11px] rounded-full bg-[#1e2330] border border-[#2a3142] text-[#8b95ab]">
          RAM: {workspace.memory.rss_mb} / {workspace.memory.budget_mb} MB ({workspace.memory.spilled_tabs} spilled)
        </span>
      </header>

      <TabBar
        tabs={workspace.tabs}
        activeTabId={workspace.active_tab_id}
        onActivate={async (id) => {
          if (!client) return;
          const r = await client.request(`/api/tabs/${id}/activate`, { method: "POST" });
          setWorkspace(r.workspace);
        }}
        onClose={async (id) => {
          if (!client) return;
          setWorkspace(await client.request(`/api/tabs/${id}`, { method: "DELETE" }));
        }}
      />

      <main className="grid grid-cols-[300px_1fr_290px] min-h-0">
        <aside className="bg-[#161a23] border-r border-[#2a3142] p-3 overflow-y-auto space-y-3 text-xs">
          <div className="bg-[#1e2330] border border-[#2a3142] rounded-lg p-3 space-y-2">
            <h3 className="text-[11px] uppercase tracking-wider text-[#8b95ab]">Analysis</h3>
            <select value={analysisType} onChange={(e) => setAnalysisType(e.target.value)} className="w-full bg-[#161a23] border border-[#2a3142] rounded p-1.5">
              <option value="bader">Bader</option>
              <option value="badelf">BadELF</option>
              <option value="elf_labeler">ELF Labeler</option>
              <option value="elf_radii">ELF Radii</option>
              <option value="overlap">Basin Overlap</option>
              <option value="critical_points">Critical Points</option>
            </select>
            {analysisType === "bader" && (
              <select value={method} onChange={(e) => setMethod(e.target.value)} className="w-full bg-[#161a23] border border-[#2a3142] rounded p-1.5">
                <option value="neargrid-weight">neargrid-weight</option>
                <option value="weight">weight</option>
                <option value="neargrid">neargrid</option>
                <option value="ongrid">ongrid</option>
              </select>
            )}
            <button onClick={runAnalysis} className="w-full py-1.5 rounded bg-[#7c5cff] font-semibold">Run Analysis</button>
          </div>

          <div className="bg-[#1e2330] border border-[#2a3142] rounded-lg p-3 space-y-2">
            <h3 className="text-[11px] uppercase tracking-wider text-[#8b95ab]">Isosurface</h3>
            <div>Value: {iso.toFixed(4)}</div>
            <input
              type="range"
              className="w-full"
              min={refMeta?.min ?? 0}
              max={refMeta?.max ?? 1}
              step={refMeta ? Math.max(1e-5, (refMeta.max - refMeta.min) / 200) : 0.005}
              value={iso}
              onChange={(e) => {
                const v = parseFloat(e.target.value);
                setIso(v);
                if (client && activeTab) client.fetchSurfaceMesh(activeTab.id, v, true).then(setMesh).catch(() => {});
              }}
              onMouseUp={() => {
                if (client && activeTab) client.fetchSurfaceMesh(activeTab.id, iso, false).then(setMesh).catch(() => {});
              }}
            />
            <div className="flex gap-2 items-center">
              <input type="color" value={isoColor} onChange={(e) => setIsoColor(e.target.value)} />
              <input type="number" min={0} max={1} step={0.05} value={isoOpacity} onChange={(e) => setIsoOpacity(parseFloat(e.target.value))} className="w-20 bg-[#161a23] border border-[#2a3142] rounded p-1" />
              <label className="flex items-center gap-1"><input type="checkbox" checked={showLattice} onChange={(e) => setShowLattice(e.target.checked)} />Cell</label>
            </div>
          </div>
        </aside>

        <section className="relative min-w-0 min-h-0">
          <Viewport3D
            geometryData={geometry}
            surfaceMesh={mesh}
            surfaceColor={isoColor}
            surfaceOpacity={isoOpacity}
            showLattice={showLattice}
            cameraPreset={camPreset}
          />
          <div className="absolute top-2 left-2 flex gap-1">
            {([["a", 1, 0, 0], ["b", 0, 1, 0], ["c", 0, 0, 1]] as const).map(([lbl, h, k, l]) => (
              <button key={lbl} onClick={() => setCamPreset({ h, k, l, nonce: Date.now() })} className="px-2 py-0.5 text-xs rounded bg-[#161a23]/80 border border-[#2a3142]">{lbl}</button>
            ))}
          </div>
        </section>

        <aside className="bg-[#161a23] border-l border-[#2a3142] p-3 overflow-y-auto text-xs">
          <h3 className="text-[11px] uppercase tracking-wider text-[#8b95ab] mb-2">Atoms</h3>
          <table className="w-full text-[11px]">
            <thead className="text-[#8b95ab]">
              <tr><th className="text-left">Label</th><th className="text-left">Charge</th><th className="text-left">Vol</th></tr>
            </thead>
            <tbody>
              {(tables.atoms || []).map((a) => (
                <tr key={a.index} className="border-t border-[#2a3142] hover:bg-[#7c5cff]/10 cursor-pointer" onClick={() => {
                  if (!client || !activeTab) return;
                  client.request(`/api/tabs/${activeTab.id}/scene`, {
                    method: "PATCH",
                    body: JSON.stringify({ visible_atoms_basins: [a.index], basin_mode: "atom" }),
                  }).then(() => client.fetchSurfaceMesh(activeTab.id, iso, false).then(setMesh));
                }}>
                  <td className="py-1">{a.label}</td>
                  <td>{a.charge != null ? a.charge.toFixed(4) : ""}</td>
                  <td>{a.volume != null ? a.volume.toFixed(2) : ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </aside>
      </main>

      <footer className="flex items-center justify-between px-3 bg-[#161a23] border-t border-[#2a3142] text-[11px] text-[#8b95ab]">
        <span>{status}</span>
        <span>BaderKit Studio · Tauri v2 + Three.js + Python Sidecar</span>
      </footer>
    </div>
  );
}
