import React, { useState } from 'react';
import { TopNavBar } from './components/TopNavBar';
import { TransportHud } from './components/TransportHud';
import { ModeSidebarPanel, WelcomeScreen } from './components/WelcomeScreen';
import { BlockAttentionConvTab } from './components/tabs/BlockAttentionConvTab';
import { EndToEndFlowTab } from './components/tabs/EndToEndFlowTab';
import { OutputCtcLatticeTab } from './components/tabs/OutputCtcLatticeTab';
import { Stage1SubsamplingTab } from './components/tabs/Stage1SubsamplingTab';
import { useConformerInspector } from './hooks/useConformerInspector';

export const App: React.FC = () => {
  const inspector = useConformerInspector({ initialTab: 'end-to-end' });
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const isWelcome = inspector.appMode === 'welcome';

  return (
    <div className="studio-shell theme-light">
      <div className="studio-window">
        <TopNavBar
          inspector={inspector}
          sidebarOpen={sidebarOpen}
          onToggleSidebar={() => setSidebarOpen((v) => !v)}
        />

        {isWelcome ? (
          <main className="studio-main welcome-host-main" aria-live="polite">
            <div className="welcome-blurred-backdrop" aria-hidden="true">
              <EndToEndFlowTab inspector={inspector} />
            </div>
            <div className="welcome-overlay-layer">
              <WelcomeScreen inspector={inspector} />
            </div>
          </main>
        ) : (
          <div className="studio-split-body">
            <aside
              id="workspace-side-panel"
              className={`studio-side-panel ${sidebarOpen ? 'is-open' : ''}`}
              aria-label="Workspace Modes"
              aria-hidden={!sidebarOpen}
            >
              <div className="studio-side-panel-inner">
                <ModeSidebarPanel
                  inspector={inspector}
                  onSelectDone={() => setSidebarOpen(false)}
                />
              </div>
            </aside>

            <div className="studio-content-column">
              {inspector.appMode === 'demo' && inspector.presets.length > 0 && (
                <div className="demo-playlist-strip" role="region" aria-label="Demo Samples">
                  <div className="demo-strip-pills">
                    {inspector.presets.map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        className={`demo-sample-btn ${inspector.activePresetId === p.id ? 'active' : ''}`}
                        onClick={() => {
                          inspector.stopAutoDemo();
                          inspector.selectPreset(p.id);
                        }}
                      >
                        {p.shortLabel}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              <main className="studio-main" aria-live="polite">
                {inspector.activeTab === 'end-to-end' && <EndToEndFlowTab inspector={inspector} />}
                {inspector.activeTab === 'stage1-subsampling' && (
                  <Stage1SubsamplingTab inspector={inspector} />
                )}
                {inspector.activeTab === 'block-attention-conv' && (
                  <BlockAttentionConvTab inspector={inspector} />
                )}
                {inspector.activeTab === 'output-ctc-lattice' && (
                  <OutputCtcLatticeTab inspector={inspector} />
                )}
              </main>
            </div>
          </div>
        )}

        {!isWelcome && <TransportHud inspector={inspector} theme="light" />}
      </div>
    </div>
  );
};

export default App;
