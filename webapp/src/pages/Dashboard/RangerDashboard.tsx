import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { AlertTriangle, MapPin, Clock, Radio } from 'lucide-react';
import { useAuth } from '@/context/AuthContext';
import { useSettings } from '@/context/SettingsContext';
import { useDetection } from '@/context/DetectionContext';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import AudioUpload from '@/components/AudioUpload';
import MicrophoneSensorPanel from '@/components/MicrophoneSensorPanel';
import MapPreview from '@/components/MapPreview';
import AlertPopup from '@/components/AlertPopup';
import { toast } from 'sonner';

const RangerDashboard = () => {
  const navigate = useNavigate();
  const { user } = useAuth();
  const { dataSourceMode } = useSettings();
  const { detections, currentDetection, setCurrentDetection } = useDetection();
  const [location, setLocation] = useState<{ lat: number; lon: number } | null>(null);
  const [showAlert, setShowAlert] = useState(false);

  useEffect(() => {
    if (!user || user.role !== 'ranger') {
      navigate('/');
    }
  }, [user, navigate]);

  useEffect(() => {
    // Get user location
    if (navigator.geolocation) {
      navigator.geolocation.getCurrentPosition(
        (position) => {
          setLocation({
            lat: position.coords.latitude,
            lon: position.coords.longitude,
          });
        },
        (error) => {
          console.error('Location error:', error);
          // Default to a sample location if permission denied
          setLocation({ lat: -1.2921, lon: 36.8219 }); // Nairobi, Kenya
          toast.info('Using default location. Enable location for accurate detection.');
        }
      );
    }
  }, []);

  useEffect(() => {
    // Show alert popup for high-priority threats
    if (currentDetection && ['Gunshot', 'Chainsaw'].includes(currentDetection.prediction)) {
      setShowAlert(true);
    }
  }, [currentDetection]);

  // Filter for high-priority threats only
  const highPriorityDetections = detections.filter(
    (d) => ['Gunshot', 'Chainsaw'].includes(d.prediction)
  );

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
      <div className="container mx-auto px-4 py-8 max-w-7xl">
        <div className="space-y-6">
          <div className="flex items-center justify-between">
            <div>
              <h1 className="text-4xl font-bold mb-2">Ranger Dashboard</h1>
              <p className="text-muted-foreground">
                High-priority threat monitoring and response
              </p>
            </div>
            <Badge variant="destructive" className="text-lg px-4 py-2">
              {highPriorityDetections.length} Active Threats
            </Badge>
          </div>

          {/* Detection Interface */}
          <Card className="glass-card">
            <CardHeader>
              <div className="flex items-center justify-between">
                <CardTitle className="flex items-center gap-2">
                  <Radio className="h-5 w-5" />
                  Threat Detection
                </CardTitle>
                <Badge variant="secondary" className="text-sm">
                  Mode: {dataSourceMode.toUpperCase()}
                </Badge>
              </div>
            </CardHeader>
            <CardContent>
              <div className="grid md:grid-cols-2 gap-6">
                {/* Data Source Panel */}
                <div>
                  {dataSourceMode === 'upload' && <AudioUpload location={location} />}
                  {dataSourceMode === 'microphone' && <MicrophoneSensorPanel location={location} />}
                  {dataSourceMode === 'sensor' && (
                    <Card className="glass-card">
                      <CardHeader>
                        <CardTitle>IoT Sensor Feed</CardTitle>
                      </CardHeader>
                      <CardContent>
                        <div className="text-center py-8 text-muted-foreground">
                          <AlertTriangle className="h-12 w-12 mx-auto mb-4" />
                          <p>IoT sensor integration pending</p>
                          <p className="text-sm mt-2">Real-time feed will appear here</p>
                        </div>
                      </CardContent>
                    </Card>
                  )}
                </div>

                {/* Results Panel */}
                <div className="space-y-6">
                  {currentDetection ? (
                    <>
                      <Card className="glass-card">
                        <CardHeader>
                          <CardTitle>Latest Detection</CardTitle>
                        </CardHeader>
                        <CardContent className="space-y-4">
                          <div className="space-y-2">
                            <div className="flex items-center justify-between">
                              <span className="text-sm text-muted-foreground">Prediction:</span>
                              <Badge variant={
                                ['Gunshot', 'Chainsaw'].includes(currentDetection.prediction) 
                                  ? 'destructive' 
                                  : 'secondary'
                              }>
                                {currentDetection.prediction}
                              </Badge>
                            </div>
                            <div className="flex items-center justify-between">
                              <span className="text-sm text-muted-foreground">Confidence:</span>
                              <span className="font-medium">{currentDetection.confidence}%</span>
                            </div>
                            <div className="flex items-center justify-between">
                              <span className="text-sm text-muted-foreground">Time:</span>
                              <span className="font-medium text-sm">
                                {new Date(currentDetection.timestamp).toLocaleString()}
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
                            {dataSourceMode === 'upload' && 'Upload an audio file to start'}
                            {dataSourceMode === 'microphone' && 'Start listening to begin monitoring'}
                            {dataSourceMode === 'sensor' && 'Waiting for sensor data'}
                          </p>
                        </div>
                      </CardContent>
                    </Card>
                  )}
                </div>
              </div>
            </CardContent>
          </Card>

          {/* Statistics */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <Card className="glass-card">
              <CardHeader className="pb-3">
                <CardTitle className="text-sm font-medium text-muted-foreground">
                  Total Alerts
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-3xl font-bold">{highPriorityDetections.length}</div>
              </CardContent>
            </Card>

            <Card className="glass-card">
              <CardHeader className="pb-3">
                <CardTitle className="text-sm font-medium text-muted-foreground">
                  Gunshot Events
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-3xl font-bold">
                  {highPriorityDetections.filter((d) => d.prediction === 'Gunshot').length}
                </div>
              </CardContent>
            </Card>

            <Card className="glass-card">
              <CardHeader className="pb-3">
                <CardTitle className="text-sm font-medium text-muted-foreground">
                  Chainsaw Events
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-3xl font-bold">
                  {highPriorityDetections.filter((d) => d.prediction === 'Chainsaw').length}
                </div>
              </CardContent>
            </Card>
          </div>

          {/* Alert List */}
          <Card className="glass-card">
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <AlertTriangle className="h-5 w-5 text-destructive" />
                Active Threat Alerts History
              </CardTitle>
            </CardHeader>
            <CardContent>
              {highPriorityDetections.length > 0 ? (
                <div className="space-y-4">
                  {highPriorityDetections.map((detection) => (
                    <div
                      key={detection.id}
                      className="p-4 rounded-xl border-2 border-destructive/30 bg-destructive/5 hover:bg-destructive/10 transition-colors"
                    >
                      <div className="flex items-start justify-between gap-4">
                        <div className="flex-1 space-y-2">
                          <div className="flex items-center gap-2">
                            <Badge variant="destructive">{detection.prediction}</Badge>
                            <span className="text-sm text-muted-foreground">
                              {detection.confidence}% confidence
                            </span>
                          </div>
                          <div className="flex items-center gap-4 text-sm text-muted-foreground">
                            <div className="flex items-center gap-1">
                              <MapPin className="h-4 w-4" />
                              {detection.location.lat.toFixed(4)}, {detection.location.lon.toFixed(4)}
                            </div>
                            <div className="flex items-center gap-1">
                              <Clock className="h-4 w-4" />
                              {new Date(detection.timestamp).toLocaleString()}
                            </div>
                          </div>
                        </div>
                        <button
                          onClick={() => {
                            if (detection.googleMapsUrl) {
                              window.open(detection.googleMapsUrl, '_blank');
                            }
                          }}
                          className="px-4 py-2 bg-primary text-primary-foreground rounded-lg hover:bg-primary/90 transition-colors"
                        >
                          View on Map
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="text-center py-12 text-muted-foreground">
                  <AlertTriangle className="h-16 w-16 mx-auto mb-4 opacity-30" />
                  <p className="text-lg">No active threats</p>
                  <p className="text-sm mt-2">All clear - continue monitoring</p>
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      </div>

      {/* Alert Popup */}
      {showAlert && currentDetection && (
        <AlertPopup
          type="danger"
          title={`⚠️ ${currentDetection.prediction} Detected!`}
          message={`High-priority threat detected with ${currentDetection.confidence}% confidence. Immediate action required.`}
          onClose={() => setShowAlert(false)}
        />
      )}
    </div>
  );
};

export default RangerDashboard;
