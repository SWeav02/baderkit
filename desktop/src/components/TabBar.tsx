import type { TabMeta } from "../api/client";

interface Props {
  tabs: TabMeta[];
  activeTabId: string | null;
  onActivate: (id: string) => void;
  onClose: (id: string) => void;
}

export function TabBar({ tabs, activeTabId, onActivate, onClose }: Props) {
  return (
    <nav className="flex items-center gap-1 px-2 py-1 bg-[#12151e] border-b border-[#2a3142] overflow-x-auto">
      {tabs.map((tab) => {
        const active = tab.id === activeTabId;
        return (
          <div
            key={tab.id}
            onClick={() => onActivate(tab.id)}
            className={`flex items-center gap-2 px-3 py-1 rounded-md cursor-pointer whitespace-nowrap text-xs border ${
              active
                ? "bg-[#1e2330] text-white border-[#2a3142]"
                : "text-[#8b95ab] border-transparent hover:bg-[#1a1f2b]"
            }`}
          >
            <span>{tab.title}</span>
            <span className="text-[10px] px-1.5 py-0.5 rounded-full bg-[#262c3d] text-[#5b8cff]">
              {tab.analysis_type || tab.kind}
              {tab.spilled ? " · disk" : ""}
            </span>
            <button
              onClick={(e) => {
                e.stopPropagation();
                onClose(tab.id);
              }}
              className="opacity-60 hover:opacity-100 hover:text-red-400 font-bold"
              title="Close tab"
            >
              ×
            </button>
          </div>
        );
      })}
    </nav>
  );
}
