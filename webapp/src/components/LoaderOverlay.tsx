import { Loader2 } from 'lucide-react';

interface LoaderOverlayProps {
  message?: string;
}

const LoaderOverlay = ({ message = 'Processing...' }: LoaderOverlayProps) => {
  return (
    <div className="fixed inset-0 bg-background/80 backdrop-blur-sm z-50 flex items-center justify-center">
      <div className="glass-card p-8 rounded-3xl shadow-2xl flex flex-col items-center gap-4">
        <Loader2 className="h-12 w-12 text-primary animate-spin" />
        <p className="text-lg font-medium text-foreground">{message}</p>
      </div>
    </div>
  );
};

export default LoaderOverlay;
