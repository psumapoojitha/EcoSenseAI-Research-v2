const API_URL = import.meta.env.VITE_API_URL || "http://localhost:5000";

export interface PredictionResponse {
  prediction: string;
  confidence: number;
  lat: number;
  lon: number;
  eventType: string;
  timestamp: string;
  location: {
    lat: number;
    lon: number;
  };
  static_map_image_url?: string;
  google_maps_url?: string;
  apple_maps_url?: string;
}

export const predictAudio = async (formData: FormData): Promise<PredictionResponse> => {
  try {
    const response = await fetch(`${API_URL}/predict`, {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      throw new Error(`API error: ${response.statusText}`);
    }

    const data = await response.json();

    const appleMapsUrl = `https://maps.apple.com/?q=${data.lat},${data.lon}`;

    return {
      prediction: data.prediction,
      confidence: data.confidence,
      lat: data.lat,
      lon: data.lon,

      eventType: data.prediction,
      timestamp: new Date().toISOString(),

      location: {
        lat: data.lat,
        lon: data.lon,
      },

      static_map_image_url: data.static_map_image_url,
      google_maps_url: data.google_maps_url,
      apple_maps_url: appleMapsUrl,
    };
  } catch (error) {
    console.error("Error predicting audio:", error);
    throw error;
  }
};

export const fetchSensorFeed = async (): Promise<PredictionResponse[]> => {
  try {
    const response = await fetch(`${API_URL}/sensor-feed`);

    if (!response.ok) {
      throw new Error(`API error: ${response.statusText}`);
    }

    return await response.json();
  } catch (error) {
    console.error("Error fetching sensor feed:", error);
    throw error;
  }
};

export const saveDetection = async (data: any) => {
  console.log("Detection to save:", data);
};
