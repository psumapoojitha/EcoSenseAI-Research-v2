import { useState, useEffect, useRef } from 'react';
import { Mic, MicOff, Radio } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { MicrophoneService, convertBlobToFormData } from '@/services/sensors';
import { predictAudio } from '@/services/api';
import { useDetection } from '@/context/DetectionContext';
import { toast } from 'sonner';

interface MicrophoneSensorPanelProps {
  location: { lat: number; lon: number };
}

const MicrophoneSensorPanel = ({ location }: MicrophoneSensorPanelProps) => {
  const [isListening, setIsListening] = useState(false);
  const [chunkCount, setChunkCount] = useState(0);
  const micServiceRef = useRef<MicrophoneService | null>(null);
  const { addDetection } = useDetection();

  // Initialize microphone service
  useEffect(() => {
    micServiceRef.current = new MicrophoneService();

    return () => {
      if (micServiceRef.current?.isActive()) {
        micServiceRef.current.stopRecording();
      }
    };
  }, []);

  // ----------------------------------------------------------------
  // HANDLE AUDIO CHUNK FROM MICROPHONE
  // ----------------------------------------------------------------
  const handleChunkReceived = async (blob: Blob) => {
    setChunkCount(prev => prev + 1);

    try {
      const formData = convertBlobToFormData(blob, location);
      const response = await predictAudio(formData);

      /*
        Backend returns:
        {
          prediction: "Gunshot",
          confidence: 0.92,
          lat: ...,
          lon: ...,
          google_maps_url: "...",
          static_map_image_url: "..."
        }
      */

      const detection = {
        id: Date.now().toString(),
        eventType: response.prediction,  // USING prediction as eventType
        prediction: response.prediction,
        confidence: response.confidence,
        timestamp: new Date().toISOString(), // backend doesn't return timestamp
        location: {
          lat: response.lat,
          lon: response.lon,
        },
        mapImageUrl: response.static_map_image_url,
        googleMapsUrl: response.google_maps_url,
        appleMapsUrl: "", // backend does not return this
      };

      addDetection(detection);

      // ==============================
      // 🔥 THREAT ALERTS
      // ==============================
      if (['Gunshot', 'Chainsaw'].includes(response.prediction)) {
        toast.error(`⚠️ ${response.prediction} detected! Confidence: ${response.confidence}`);
      } else if (response.prediction !== 'Background') {
        toast.info(`🔊 ${response.prediction} detected`);
      }

    } catch (error) {
      console.error("Error processing audio chunk:", error);
      toast.error("Failed to process audio");
    }
  };

  // ----------------------------------------------------------------
  // START LISTENING
  // ----------------------------------------------------------------
  const startListening = async () => {
    try {
      await micServiceRef.current?.startRecording(handleChunkReceived, 1000);
      setIsListening(true);
      setChunkCount(0);
      toast.success('Microphone sensor activated');
    } catch (error) {
      console.error('Microphone error:', error);
      toast.error('Failed to access microphone. Please grant permission.');
    }
  };

  // ----------------------------------------------------------------
  // STOP LISTENING
  // ----------------------------------------------------------------
  const stopListening = () => {
    micServiceRef.current?.stopRecording();
    setIsListening(false);
    toast.info('Microphone sensor deactivated');
  };

  // ----------------------------------------------------------------
  // UI
  // ----------------------------------------------------------------
  return (
    <Card className="glass-card">
      <CardHeader>
        <div className="flex items-center justify-between">
          <div>
            <CardTitle className="flex items-center gap-2">
              <Radio className="h-5 w-5 text-primary" />
              Local Microphone Sensor
            </CardTitle>
            <CardDescription className="mt-2">
              Captures 1-second chunks and sends them to backend for real-time detection
            </CardDescription>
          </div>

          {isListening && (
            <Badge variant="destructive" className="animate-pulse-soft">
              <Radio className="h-3 w-3 mr-1" />
              Live
            </Badge>
          )}
        </div>
      </CardHeader>

      <CardContent className="space-y-4">
        <div className="bg-muted/50 rounded-xl p-6 text-center">
          {isListening ? (
            <div className="space-y-3">
              <div className="flex items-center justify-center">
                <div className="relative">
                  <Mic className="h-16 w-16 text-primary animate-pulse" />
                  <div className="absolute inset-0 rounded-full border-4 border-primary/30 animate-ping" />
                </div>
              </div>

              <p className="font-medium text-foreground">Listening to environment...</p>
              <p className="text-sm text-muted-foreground">
                Chunks analyzed: {chunkCount}
              </p>
            </div>
          ) : (
            <div className="space-y-3">
              <MicOff className="h-16 w-16 text-muted-foreground mx-auto" />
              <p className="text-muted-foreground">Ready to start monitoring</p>
            </div>
          )}
        </div>

        <Button
          onClick={isListening ? stopListening : startListening}
          variant={isListening ? 'destructive' : 'default'}
          size="lg"
          className="w-full"
        >
          {isListening ? (
            <>
              <MicOff className="h-5 w-5 mr-2" />
              Stop Listening
            </>
          ) : (
            <>
              <Mic className="h-5 w-5 mr-2" />
              Start Listening
            </>
          )}
        </Button>

        <div className="text-xs text-muted-foreground space-y-1">
          <p>• Microphone permission required</p>
          <p>• Sends 1-second audio chunks to /predict endpoint</p>
          <p>• Alerts shown for non-background events</p>
        </div>
      </CardContent>
    </Card>
  );
};

export default MicrophoneSensorPanel;
