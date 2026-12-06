import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { MapPin, AlertTriangle } from "lucide-react";
import { useAuth } from "@/context/AuthContext";
import { useSettings } from "@/context/SettingsContext";
import { useDetection } from "@/context/DetectionContext";
import { useLocation as useGeoLocation } from "@/context/LocationContext";

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

import AudioUpload from "@/components/AudioUpload";
import MicrophoneSensorPanel from "@/components/MicrophoneSensorPanel";
import MapPreview from "@/components/MapPreview";
import AlertPopup from "@/components/AlertPopup";

const Detection = () => {
  const navigate = useNavigate();
  const { isAuthenticated } = useAuth();
  const { dataSourceMode } = useSettings();
  const { currentDetection } = useDetection();

  // ⭐ Use global LocationContext instead of local state
  const { location, requestLocation, permissionState } = useGeoLocation();

  const [showAlert, setShowAlert] = useState(false);

  // Redirect if not logged in
  useEffect(() => {
    if (!isAuthenticated) navigate("/login");
  }, [isAuthenticated]);

  // Request location if not yet available
  useEffect(() => {
    if (!location && permissionState !== "denied") {
      requestLocation();
    }
  }, [location, permissionState]);

  // Threat popup
  useEffect(() => {
    if (
      currentDetection &&
      ["Gunshot", "Chainsaw"].includes(currentDetection.prediction)
    ) {
      setShowAlert(true);
    }
  }, [currentDetection]);

  // Wait for location
  if (!location) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <Card className="glass-card p-8">
          <div className="flex flex-col items-center gap-4">
            <MapPin className="h-12 w-12 text-primary animate-pulse" />
            <p className="text-lg font-medium">Getting your location...</p>
          </div>
        </Card>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gradient-to-b from-background to-forest-light/10">
      <div className="container mx-auto px-4 py-8 max-w-6xl">
        <div className="space-y-8">
          {/* Hero Section */}
          <div className="text-center space-y-4">
            <h1 className="text-4xl md:text-5xl font-bold bg-gradient-to-r from-primary via-nature-accent to-forest-dark bg-clip-text text-transparent">
              Acoustic Poaching Detection
            </h1>
            <p className="text-lg text-muted-foreground max-w-2xl mx-auto">
              Advanced AI-powered system for real-time wildlife protection and
              conservation monitoring
            </p>
            <Badge variant="secondary" className="text-sm">
              Current Mode: {dataSourceMode.toUpperCase()}
            </Badge>
          </div>

          {/* Data Source Panel */}
          <div className="grid md:grid-cols-2 gap-6">
            <div>
              {dataSourceMode === "upload" && (
                <AudioUpload location={location} />
              )}
              {dataSourceMode === "microphone" && (
                <MicrophoneSensorPanel location={location} />
              )}

              {dataSourceMode === "sensor" && (
                <Card className="glass-card">
                  <CardHeader>
                    <CardTitle>IoT Sensor Feed</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <div className="text-center py-8 text-muted-foreground">
                      <AlertTriangle className="h-12 w-12 mx-auto mb-4" />
                      <p>IoT sensor integration pending</p>
                      <p className="text-sm mt-2">
                        Real-time feed will appear here
                      </p>
                    </div>
                  </CardContent>
                </Card>
              )}
            </div>

            {/* Detection Results */}
            <div className="space-y-6">
              {currentDetection ? (
                <>
                  <Card className="glass-card">
                    <CardHeader>
                      <CardTitle>Detection Result</CardTitle>
                    </CardHeader>
                    <CardContent className="space-y-4">
                      <div className="space-y-2">
                        <div className="flex items-center justify-between">
                          <span className="text-sm text-muted-foreground">
                            Prediction:
                          </span>
                          <Badge
                            variant={
                              ["Gunshot", "Chainsaw"].includes(
                                currentDetection.prediction
                              )
                                ? "destructive"
                                : "secondary"
                            }
                          >
                            {currentDetection.prediction}
                          </Badge>
                        </div>

                        <div className="flex items-center justify-between">
                          <span className="text-sm text-muted-foreground">
                            Confidence:
                          </span>
                          <span className="font-medium">
                            {currentDetection.confidence}%
                          </span>
                        </div>

                        <div className="flex items-center justify-between">
                          <span className="text-sm text-muted-foreground">
                            Time:
                          </span>
                          <span className="font-medium text-sm">
                            {new Date(
                              currentDetection.timestamp
                            ).toLocaleString()}
                          </span>
                        </div>
                      </div>
                    </CardContent>
                  </Card>

                  <MapPreview
                    location={currentDetection.location}
                    mapImageUrl={currentDetection.mapImageUrl}
                    googleMapsUrl={currentDetection.googleMapsUrl}
                    appleMapsUrl={currentDetection.appleMapsUrl}
                  />
                </>
              ) : (
                <Card className="glass-card">
                  <CardContent className="pt-6">
                    <div className="text-center py-12 text-muted-foreground">
                      <AlertTriangle className="h-16 w-16 mx-auto mb-4 opacity-30" />
                      <p className="text-lg">No detections yet</p>
                      <p className="text-sm mt-2">
                        {dataSourceMode === "upload" &&
                          "Upload an audio file to start"}
                        {dataSourceMode === "microphone" &&
                          "Start listening to begin monitoring"}
                        {dataSourceMode === "sensor" &&
                          "Waiting for sensor data"}
                      </p>
                    </div>
                  </CardContent>
                </Card>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* High Alert Popup */}
      {showAlert && currentDetection && (
        <AlertPopup
          type="danger"
          title={`⚠️ ${currentDetection.prediction} Detected!`}
          message={`High-priority threat detected with ${currentDetection.confidence}% confidence.`}
          onClose={() => setShowAlert(false)}
        />
      )}
    </div>
  );
};

export default Detection;
