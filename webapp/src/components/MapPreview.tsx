import { MapPin, ExternalLink } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';

interface MapPreviewProps {
  location: {
    lat: number;
    lon: number;
  };
  mapImageUrl?: string;
  googleMapsUrl?: string;
  appleMapsUrl?: string;
}

const MapPreview = ({ location, mapImageUrl, googleMapsUrl, appleMapsUrl }: MapPreviewProps) => {
  const defaultGoogleUrl = `https://www.google.com/maps?q=${location.lat},${location.lon}`;
  const defaultAppleUrl = `https://maps.apple.com/?ll=${location.lat},${location.lon}`;

  return (
    <Card className="glass-card">
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <MapPin className="h-5 w-5 text-primary" />
          Detection Location
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="rounded-xl overflow-hidden border border-border bg-muted">
          {mapImageUrl ? (
            <img src={mapImageUrl} alt="Location Map" className="w-full h-48 object-cover" />
          ) : (
            <div className="w-full h-48 flex items-center justify-center">
              <MapPin className="h-16 w-16 text-muted-foreground opacity-30" />
            </div>
          )}
        </div>

        <div className="text-sm text-muted-foreground">
          <p>Latitude: {location.lat.toFixed(6)}</p>
          <p>Longitude: {location.lon.toFixed(6)}</p>
        </div>

        <div className="flex gap-2">
          <Button
            variant="outline"
            size="sm"
            className="flex-1"
            onClick={() => window.open(googleMapsUrl || defaultGoogleUrl, '_blank')}
          >
            <ExternalLink className="h-4 w-4 mr-2" />
            Google Maps
          </Button>
          <Button
            variant="outline"
            size="sm"
            className="flex-1"
            onClick={() => window.open(appleMapsUrl || defaultAppleUrl, '_blank')}
          >
            <ExternalLink className="h-4 w-4 mr-2" />
            Apple Maps
          </Button>
        </div>
      </CardContent>
    </Card>
  );
};

export default MapPreview;
