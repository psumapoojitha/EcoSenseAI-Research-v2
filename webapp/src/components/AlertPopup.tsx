import { AlertTriangle, CheckCircle, Info, X } from 'lucide-react';
import { Button } from '@/components/ui/button';

interface AlertPopupProps {
  type: 'danger' | 'warning' | 'success' | 'info';
  title: string;
  message: string;
  onClose: () => void;
}

const AlertPopup = ({ type, title, message, onClose }: AlertPopupProps) => {
  const getIcon = () => {
    switch (type) {
      case 'danger':
        return <AlertTriangle className="h-16 w-16 text-destructive-foreground" />;
      case 'warning':
        return <AlertTriangle className="h-16 w-16 text-warning-foreground" />;
      case 'success':
        return <CheckCircle className="h-16 w-16 text-success-foreground" />;
      default:
        return <Info className="h-16 w-16 text-primary-foreground" />;
    }
  };

  const getColorClass = () => {
    switch (type) {
      case 'danger':
        return 'alert-danger';
      case 'warning':
        return 'alert-warning';
      case 'success':
        return 'alert-success';
      default:
        return 'bg-primary text-primary-foreground';
    }
  };

  return (
    <div className="fixed inset-0 bg-background/90 backdrop-blur-md z-50 flex items-center justify-center p-4 animate-fade-in">
      <div className={`${getColorClass()} rounded-3xl p-8 max-w-md w-full shadow-2xl relative animate-slide-up`}>
        <Button
          variant="ghost"
          size="icon"
          className="absolute top-4 right-4 text-current hover:bg-black/10"
          onClick={onClose}
        >
          <X className="h-5 w-5" />
        </Button>

        <div className="flex flex-col items-center text-center gap-4">
          <div className="animate-pulse-alert">
            {getIcon()}
          </div>
          <h2 className="text-2xl font-bold">{title}</h2>
          <p className="text-lg opacity-90">{message}</p>

          <Button
            onClick={onClose}
            variant="secondary"
            size="lg"
            className="mt-4 min-w-[120px]"
          >
            Acknowledge
          </Button>
        </div>
      </div>
    </div>
  );
};

export default AlertPopup;
