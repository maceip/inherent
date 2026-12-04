import React from 'react';
import { TopNavBar } from './components/TopNavBar';
import { TransportHud } from './components/TransportHud';
import { BlockAttentionConvTab } from './components/tabs/BlockAttentionConvTab';
import { EndToEndFlowTab } from './components/tabs/EndToEndFlowTab';
import { OutputCtcLatticeTab } from './components/tabs/OutputCtcLatticeTab';
import { Stage1SubsamplingTab } from './components/tabs/Stage1SubsamplingTab';
import { useConformerInspector } from './hooks/useConformerInspector';
import { INSPECTOR_TABS } from './types/conformer';

export const App: React.FC = () => {
  const inspector = useConformerInspector({ initialTab: 'end-to-end' });
  const currentTab = INSPECTOR_TABS.find((t) => t.id === inspector.activeTab) ?? INSPECTOR_TABS[0];
  const isDarkTab = currentTab.theme === 'dark';

  return (
    <div className={`studio-shell ${isDarkTab ? 'theme-dark' : 'theme-light'}`}>
      <div className="studio-window">
        <TopNavBar inspector={inspector} />

        <TransportHud
          inspector={inspector}
          theme={currentTab.theme}
          compactTimecode={
            inspector.activeTab === 'stage1-subsampling' ||
            inspector.activeTab === 'block-attention-conv'
          }
        />

        {inspector.activePreset && (
          <div className={`preset-diagnostic-bar ${isDarkTab ? 'is-dark' : 'is-light'}`} role="note">
            <span className="preset-diag-tag">{inspector.activePreset.shortLabel}</span>
            <span className="preset-diag-text">{inspector.activePreset.failureMode}</span>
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
  );
};

export default App;
