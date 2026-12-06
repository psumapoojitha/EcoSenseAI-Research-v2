import { useState } from 'react';
import { Upload, FileAudio } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Card, CardContent } from '@/components/ui/card';
import { predictAudio } from '@/services/api';
import { useDetection } from '@/context/DetectionContext';
import { toast } from 'sonner';
import LoaderOverlay from './LoaderOverlay';

interface AudioUploadProps {
  location: { lat: number; lon: number };
}

const AudioUpload = ({ location }: AudioUploadProps) => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const { addDetection } = useDetection();

  const handleFileSelect = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      setSelectedFile(file);
    }
  };

  const handleUpload = async () => {
    if (!selectedFile) {
      toast.error('Please select an audio file');
      return;
    }

    setIsProcessing(true);

    try {
      const formData = new FormData();
      formData.append('audio', selectedFile);
      formData.append('location', `${location.lat},${location.lon}`);
      formData.append('source', 'upload');

      const response = await predictAudio(formData);

      addDetection({
        id: Date.now().toString(),
        eventType: response.eventType,
        prediction: response.prediction,
        confidence: response.confidence,
        timestamp: response.timestamp,
        location: response.location,
        mapImageUrl: response.static_map_image_url,
        googleMapsUrl: response.google_maps_url,
        appleMapsUrl: response.apple_maps_url,
      });

      toast.success('Audio processed successfully');
      setSelectedFile(null);
    } catch (error) {
      console.error('Upload error:', error);
      toast.error('Failed to process audio');
    } finally {
      setIsProcessing(false);
    }
  };

  return (
    <>
      {isProcessing && <LoaderOverlay message="Analyzing audio..." />}
      
      <Card className="glass-card">
        <CardContent className="pt-6">
          <div className="space-y-4">
            <div className="border-2 border-dashed border-border rounded-xl p-8 text-center hover:border-primary transition-colors cursor-pointer">
              <input
                type="file"
                accept=".wav,.mp3,.webm"
                onChange={handleFileSelect}
                className="hidden"
                id="audio-upload"
              />
              <label htmlFor="audio-upload" className="cursor-pointer flex flex-col items-center gap-3">
                {selectedFile ? (
                  <>
                    <FileAudio className="h-12 w-12 text-primary" />
                    <div>
                      <p className="font-medium text-foreground">{selectedFile.name}</p>
                      <p className="text-sm text-muted-foreground">
                        {(selectedFile.size / 1024 / 1024).toFixed(2)} MB
                      </p>
                    </div>
                  </>
                ) : (
                  <>
                    <Upload className="h-12 w-12 text-muted-foreground" />
                    <div>
                      <p className="font-medium text-foreground">Click to upload audio</p>
                      <p className="text-sm text-muted-foreground">WAV, MP3, or WebM</p>
                    </div>
                  </>
                )}
              </label>
            </div>

            <Button
              onClick={handleUpload}
              disabled={!selectedFile || isProcessing}
              className="w-full"
              size="lg"
            >
              <Upload className="h-5 w-5 mr-2" />
              Analyze Audio
            </Button>
          </div>
        </CardContent>
      </Card>
    </>
  );
};

export default AudioUpload;
