import { useState, useEffect } from 'react';
import { Upload, Radio, Satellite, Save, User, Mail, Shield as ShieldIcon, Trash2, AlertTriangle } from 'lucide-react';
import { useNavigate } from 'react-router-dom';
import { useAuth } from '@/context/AuthContext';
import { useSettings, DataSourceMode } from '@/context/SettingsContext';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from '@/components/ui/alert-dialog';
import { toast } from 'sonner';

const AnalystSettings = () => {
  const navigate = useNavigate();
  const { user, logout } = useAuth();
  const { dataSourceMode, setDataSourceMode } = useSettings();
  
  const [selectedMode, setSelectedMode] = useState<DataSourceMode>(dataSourceMode);
  const [isEditingProfile, setIsEditingProfile] = useState(false);
  const [profileData, setProfileData] = useState({
    name: user?.name || '',
    email: user?.email || '',
  });

  useEffect(() => {
    if (!user || user.role !== 'analyst') {
      navigate('/');
    }
  }, [user, navigate]);

  const handleSaveDataSource = () => {
    setDataSourceMode(selectedMode);
    toast.success('Data source settings saved successfully');
  };

  const handleSaveProfile = () => {
    const updatedUser = { ...user!, name: profileData.name, email: profileData.email };
    localStorage.setItem('ecosense_user', JSON.stringify(updatedUser));
    setIsEditingProfile(false);
    toast.success('Profile updated successfully');
    window.location.reload();
  };

  const handleDeleteAccount = () => {
    localStorage.removeItem('ecosense_user');
    toast.success('Account deleted successfully');
    logout();
    navigate('/');
  };

  const modes: Array<{ value: DataSourceMode; icon: any; title: string; description: string }> = [
    {
      value: 'upload',
      icon: Upload,
      title: 'Upload Mode',
      description: 'Manually upload audio files for analysis',
    },
    {
      value: 'sensor',
      icon: Satellite,
      title: 'IoT Sensor Feed',
      description: 'Connect to real-time IoT sensor network',
    },
    {
      value: 'microphone',
      icon: Radio,
      title: 'Local Microphone Sensor',
      description: 'Use your device microphone as a virtual sensor',
    },
  ];

  return (
    <div className="min-h-screen bg-gradient-to-b from-background to-forest-light/10">
      <div className="container mx-auto px-4 py-8 max-w-4xl">
        <div className="space-y-6">
          <div>
            <h1 className="text-4xl font-bold mb-2">Analyst Settings</h1>
            <p className="text-muted-foreground">
              Manage your profile and analysis preferences
            </p>
          </div>

          {/* Personal Information */}
          <Card className="glass-card">
            <CardHeader>
              <CardTitle>Personal Information</CardTitle>
              <CardDescription>
                View and update your account details
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">
              <div className="space-y-4">
                <div className="space-y-2">
                  <Label htmlFor="name" className="flex items-center gap-2">
                    <User className="h-4 w-4" />
                    Name
                  </Label>
                  {isEditingProfile ? (
                    <Input
                      id="name"
                      value={profileData.name}
                      onChange={(e) => setProfileData({ ...profileData, name: e.target.value })}
                      placeholder="Enter your name"
                    />
                  ) : (
                    <div className="bg-muted p-3 rounded-lg">
                      {user?.name}
                    </div>
                  )}
                </div>

                <div className="space-y-2">
                  <Label htmlFor="email" className="flex items-center gap-2">
                    <Mail className="h-4 w-4" />
                    Email
                  </Label>
                  {isEditingProfile ? (
                    <Input
                      id="email"
                      type="email"
                      value={profileData.email}
                      onChange={(e) => setProfileData({ ...profileData, email: e.target.value })}
                      placeholder="Enter your email"
                    />
                  ) : (
                    <div className="bg-muted p-3 rounded-lg">
                      {user?.email}
                    </div>
                  )}
                </div>

                <div className="space-y-2">
                  <Label className="flex items-center gap-2">
                    <ShieldIcon className="h-4 w-4" />
                    Role
                  </Label>
                  <div className="bg-muted p-3 rounded-lg capitalize">
                    System Analyst
                  </div>
                </div>
              </div>

              <div className="pt-4 border-t border-border flex gap-2">
                {isEditingProfile ? (
                  <>
                    <Button onClick={handleSaveProfile} size="lg" className="gap-2">
                      <Save className="h-5 w-5" />
                      Save Changes
                    </Button>
                    <Button 
                      onClick={() => {
                        setIsEditingProfile(false);
                        setProfileData({ name: user?.name || '', email: user?.email || '' });
                      }} 
                      variant="outline" 
                      size="lg"
                    >
                      Cancel
                    </Button>
                  </>
                ) : (
                  <Button onClick={() => setIsEditingProfile(true)} variant="outline" size="lg">
                    Edit Profile
                  </Button>
                )}
              </div>
            </CardContent>
          </Card>

          {/* Data Source Mode */}
          <Card className="glass-card">
            <CardHeader>
              <CardTitle>Analysis Data Source</CardTitle>
              <CardDescription>
                Choose how you want to provide audio data for biodiversity analysis
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">
              <div className="space-y-4">
                <Label className="text-base font-medium">Select Mode:</Label>
                <div className="grid gap-4">
                  {modes.map((mode) => {
                    const Icon = mode.icon;
                    const isSelected = selectedMode === mode.value;

                    return (
                      <button
                        key={mode.value}
                        onClick={() => setSelectedMode(mode.value)}
                        className={`
                          relative p-6 rounded-xl border-2 text-left transition-all
                          ${isSelected
                            ? 'border-primary bg-primary/5 shadow-md'
                            : 'border-border hover:border-primary/50 hover:bg-muted/30'
                          }
                        `}
                      >
                        <div className="flex items-start gap-4">
                          <div className={`
                            p-3 rounded-lg
                            ${isSelected ? 'bg-primary text-primary-foreground' : 'bg-muted text-muted-foreground'}
                          `}>
                            <Icon className="h-6 w-6" />
                          </div>
                          <div className="flex-1">
                            <h3 className="font-semibold text-lg mb-1">{mode.title}</h3>
                            <p className="text-sm text-muted-foreground">{mode.description}</p>
                          </div>
                          {isSelected && (
                            <div className="absolute top-4 right-4">
                              <div className="h-3 w-3 rounded-full bg-primary animate-pulse" />
                            </div>
                          )}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="pt-4 border-t border-border">
                <Button onClick={handleSaveDataSource} size="lg" className="gap-2">
                  <Save className="h-5 w-5" />
                  Save Settings
                </Button>
              </div>
            </CardContent>
          </Card>

          {/* API Configuration */}
          <Card className="glass-card">
            <CardHeader>
              <CardTitle>API Configuration</CardTitle>
              <CardDescription>Backend endpoint configuration</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="space-y-2">
                <Label>Backend URL</Label>
                <div className="bg-muted p-3 rounded-lg font-mono text-sm">
                  {import.meta.env.VITE_API_URL || 'http://localhost:5000'}
                </div>
                <p className="text-xs text-muted-foreground">
                  Configure via <code className="bg-muted px-1 py-0.5 rounded">VITE_API_URL</code> environment variable
                </p>
              </div>
            </CardContent>
          </Card>

          {/* Danger Zone */}
          <Card className="glass-card border-destructive/50">
            <CardHeader>
              <CardTitle className="text-destructive flex items-center gap-2">
                <AlertTriangle className="h-5 w-5" />
                Danger Zone
              </CardTitle>
              <CardDescription>
                Irreversible actions that will permanently affect your account
              </CardDescription>
            </CardHeader>
            <CardContent>
              <AlertDialog>
                <AlertDialogTrigger asChild>
                  <Button variant="destructive" size="lg" className="gap-2">
                    <Trash2 className="h-5 w-5" />
                    Delete Account
                  </Button>
                </AlertDialogTrigger>
                <AlertDialogContent>
                  <AlertDialogHeader>
                    <AlertDialogTitle>Are you absolutely sure?</AlertDialogTitle>
                    <AlertDialogDescription>
                      This action cannot be undone. This will permanently delete your account
                      and remove all your data from our servers.
                    </AlertDialogDescription>
                  </AlertDialogHeader>
                  <AlertDialogFooter>
                    <AlertDialogCancel>Cancel</AlertDialogCancel>
                    <AlertDialogAction
                      onClick={handleDeleteAccount}
                      className="bg-destructive text-destructive-foreground hover:bg-destructive/90"
                    >
                      Delete Account
                    </AlertDialogAction>
                  </AlertDialogFooter>
                </AlertDialogContent>
              </AlertDialog>
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
};

export default AnalystSettings;
