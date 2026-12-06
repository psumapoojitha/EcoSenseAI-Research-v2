import React, { createContext, useContext, useState, useEffect } from 'react';

export type DataSourceMode = 'upload' | 'sensor' | 'microphone';

interface SettingsContextType {
  dataSourceMode: DataSourceMode;
  setDataSourceMode: (mode: DataSourceMode) => void;
  apiUrl: string;
}

const SettingsContext = createContext<SettingsContextType | undefined>(undefined);

export const SettingsProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [dataSourceMode, setDataSourceModeState] = useState<DataSourceMode>('upload');
  const apiUrl = import.meta.env.VITE_API_URL || 'http://localhost:5000';

  useEffect(() => {
    const saved = localStorage.getItem('ecosense_data_source_mode');
    if (saved && ['upload', 'sensor', 'microphone'].includes(saved)) {
      setDataSourceModeState(saved as DataSourceMode);
    }
  }, []);

  const setDataSourceMode = (mode: DataSourceMode) => {
    setDataSourceModeState(mode);
    localStorage.setItem('ecosense_data_source_mode', mode);
  };

  return (
    <SettingsContext.Provider value={{ dataSourceMode, setDataSourceMode, apiUrl }}>
      {children}
    </SettingsContext.Provider>
  );
};

export const useSettings = () => {
  const context = useContext(SettingsContext);
  if (!context) {
    throw new Error('useSettings must be used within SettingsProvider');
  }
  return context;
};
