import React from 'react';
import { TopNavBar } from './components/TopNavBar';
import { TransportHud } from './components/TransportHud';
import { WelcomeScreen } from './components/WelcomeScreen';
import { BlockAttentionConvTab } from './components/tabs/BlockAttentionConvTab';
import { EndToEndFlowTab } from './components/tabs/EndToEndFlowTab';
import { OutputCtcLatticeTab } from './components/tabs/OutputCtcLatticeTab';
import { Stage1SubsamplingTab } from './components/tabs/Stage1SubsamplingTab';
import { useConformerInspector } from './hooks/useConformerInspector';

export const App: React.FC = () => {
  const inspector = useConformerInspector({ initialTab: 'end-to-end' });
  const isWelcome = inspector.appMode === 'welcome';

  return (
    <div className="studio-shell theme-light">
      <div className="studio-window genie-open">
        <TopNavBar inspector={inspector} />

        {inspector.appMode === 'demo' && inspector.presets.length > 0 && (
          <div className="demo-playlist-strip" role="region" aria-label="Automated Demo Samples">
            <span className="demo-strip-label">
              {inspector.isAutoDemoRunning ? 'Auto Demo (Muted):' : 'Demo Samples:'}
            </span>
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
            {inspector.isAutoDemoRunning && (
              <button
                type="button"
                className="demo-stop-btn"
                onClick={inspector.stopAutoDemo}
              >
                Stop Auto
              </button>
            )}
          </div>
        )}

        <main className="studio-main" aria-live="polite">
          {isWelcome ? (
            <WelcomeScreen inspector={inspector} />
          ) : (
            <>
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
            </>
          )}
        </main>

        {!isWelcome && <TransportHud inspector={inspector} theme="light" />}
      </div>
    </div>
  );
};

export default App;
