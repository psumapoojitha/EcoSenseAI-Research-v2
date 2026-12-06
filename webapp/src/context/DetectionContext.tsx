import React, { createContext, useContext, useState } from 'react';

export interface Detection {
  id: string;
  eventType: string;
  prediction: string;
  confidence: number;
  timestamp: string;
  location: {
    lat: number;
    lon: number;
  };
  audioUrl?: string;
  mapImageUrl?: string;
  googleMapsUrl?: string;
  appleMapsUrl?: string;
}

interface DetectionContextType {
  detections: Detection[];
  addDetection: (detection: Detection) => void;
  clearDetections: () => void;
  currentDetection: Detection | null;
  setCurrentDetection: (detection: Detection | null) => void;
}

const DetectionContext = createContext<DetectionContextType | undefined>(undefined);

export const DetectionProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [detections, setDetections] = useState<Detection[]>([]);
  const [currentDetection, setCurrentDetection] = useState<Detection | null>(null);

  const addDetection = (detection: Detection) => {
    setDetections(prev => [detection, ...prev]);
    setCurrentDetection(detection);
  };

  const clearDetections = () => {
    setDetections([]);
    setCurrentDetection(null);
  };

  return (
    <DetectionContext.Provider 
      value={{ 
        detections, 
        addDetection, 
        clearDetections,
        currentDetection,
        setCurrentDetection
      }}
    >
      {children}
    </DetectionContext.Provider>
  );
};

export const useDetection = () => {
  const context = useContext(DetectionContext);
  if (!context) {
    throw new Error('useDetection must be used within DetectionProvider');
  }
  return context;
};
