import { Link } from 'react-router-dom';
import { Shield, Mic, Brain, MapPin, Radio, TrendingUp } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Card, CardContent } from '@/components/ui/card';
import forestHero from '@/assets/forest-hero.jpg';

const Home = () => {
  return (
    <div className="min-h-screen">
      {/* Hero Section */}
      <section className="relative h-[600px] flex items-center justify-center overflow-hidden">
        <div className="absolute inset-0 z-0">
          <img 
            src={forestHero} 
            alt="Forest landscape" 
            className="w-full h-full object-cover"
          />
          <div className="absolute inset-0 bg-gradient-to-b from-background/80 via-background/60 to-background" />
        </div>
        
        <div className="relative z-10 container mx-auto px-4 text-center space-y-6">
          <div className="flex justify-center mb-4">
            <Shield className="h-20 w-20 text-primary animate-pulse" />
          </div>
          <h1 className="text-5xl md:text-7xl font-bold bg-gradient-to-r from-primary via-nature-accent to-forest-dark bg-clip-text text-transparent">
            EcoSense
          </h1>
          <p className="text-xl md:text-2xl text-foreground/90 max-w-3xl mx-auto font-medium">
            Advanced AI-Powered Acoustic Anti-Poaching Detection System
          </p>
          <p className="text-lg text-muted-foreground max-w-2xl mx-auto">
            Protecting wildlife through real-time acoustic monitoring and intelligent threat detection
          </p>
          
          <div className="flex flex-col sm:flex-row gap-4 justify-center pt-4">
            <Link to="/register">
              <Button size="lg" className="text-lg px-8">
                Get Started
              </Button>
            </Link>
            <Link to="/login">
              <Button size="lg" variant="outline" className="text-lg px-8">
                Sign In
              </Button>
            </Link>
          </div>
        </div>
      </section>

      {/* Features Section */}
      <section className="py-20 bg-gradient-to-b from-background to-forest-light/10">
        <div className="container mx-auto px-4">
          <div className="text-center mb-12">
            <h2 className="text-4xl font-bold mb-4">How It Works</h2>
            <p className="text-muted-foreground text-lg max-w-2xl mx-auto">
              Leveraging cutting-edge AI and acoustic analysis to detect and prevent poaching activities in real-time
            </p>
          </div>

          <div className="grid md:grid-cols-3 gap-8 max-w-5xl mx-auto">
            <Card className="glass-card border-2 hover:border-primary/50 transition-all">
              <CardContent className="pt-6 text-center space-y-4">
                <div className="flex justify-center">
                  <div className="p-4 bg-primary/10 rounded-2xl">
                    <Mic className="h-12 w-12 text-primary" />
                  </div>
                </div>
                <h3 className="text-xl font-bold">Real-Time Monitoring</h3>
                <p className="text-muted-foreground">
                  Continuous acoustic monitoring through IoT sensors and microphone feeds detecting suspicious sounds 24/7
                </p>
              </CardContent>
            </Card>

            <Card className="glass-card border-2 hover:border-primary/50 transition-all">
              <CardContent className="pt-6 text-center space-y-4">
                <div className="flex justify-center">
                  <div className="p-4 bg-primary/10 rounded-2xl">
                    <Brain className="h-12 w-12 text-primary" />
                  </div>
                </div>
                <h3 className="text-xl font-bold">AI-Powered Detection</h3>
                <p className="text-muted-foreground">
                  Deep learning models instantly classify sounds including gunshots, chainsaws, and animal calls with high accuracy
                </p>
              </CardContent>
            </Card>

            <Card className="glass-card border-2 hover:border-primary/50 transition-all">
              <CardContent className="pt-6 text-center space-y-4">
                <div className="flex justify-center">
                  <div className="p-4 bg-primary/10 rounded-2xl">
                    <MapPin className="h-12 w-12 text-primary" />
                  </div>
                </div>
                <h3 className="text-xl font-bold">Location Tracking</h3>
                <p className="text-muted-foreground">
                  Precise geolocation mapping of threats with instant alerts and coordinates for rapid response teams
                </p>
              </CardContent>
            </Card>
          </div>
        </div>
      </section>

      {/* Roles Section */}
      <section className="py-20 bg-gradient-to-b from-forest-light/10 to-background">
        <div className="container mx-auto px-4">
          <div className="text-center mb-12">
            <h2 className="text-4xl font-bold mb-4">Built for Your Team</h2>
            <p className="text-muted-foreground text-lg max-w-2xl mx-auto">
              Role-based dashboards designed for park rangers, analysts, and administrators
            </p>
          </div>

          <div className="grid md:grid-cols-3 gap-8 max-w-5xl mx-auto">
            <Card className="glass-card">
              <CardContent className="pt-6 space-y-4">
                <div className="flex justify-center">
                  <Radio className="h-10 w-10 text-primary" />
                </div>
                <h3 className="text-xl font-bold text-center">Park Rangers</h3>
                <ul className="space-y-2 text-sm text-muted-foreground">
                  <li>• Real-time high-priority threat alerts</li>
                  <li>• Interactive GIS map with markers</li>
                  <li>• Audio playback for verification</li>
                  <li>• GPS-enabled rapid response</li>
                </ul>
              </CardContent>
            </Card>

            <Card className="glass-card">
              <CardContent className="pt-6 space-y-4">
                <div className="flex justify-center">
                  <TrendingUp className="h-10 w-10 text-primary" />
                </div>
                <h3 className="text-xl font-bold text-center">System Analysts</h3>
                <ul className="space-y-2 text-sm text-muted-foreground">
                  <li>• Complete acoustic event history</li>
                  <li>• Biodiversity metrics & analytics</li>
                  <li>• Heatmaps and trend analysis</li>
                  <li>• Custom data visualization</li>
                </ul>
              </CardContent>
            </Card>

            <Card className="glass-card">
              <CardContent className="pt-6 space-y-4">
                <div className="flex justify-center">
                  <Shield className="h-10 w-10 text-primary" />
                </div>
                <h3 className="text-xl font-bold text-center">Administrators</h3>
                <ul className="space-y-2 text-sm text-muted-foreground">
                  <li>• Full system access & control</li>
                  <li>• User and role management</li>
                  <li>• Sensor configuration & health</li>
                  <li>• Model deployment & updates</li>
                </ul>
              </CardContent>
            </Card>
          </div>
        </div>
      </section>

      {/* CTA Section */}
      <section className="py-20 bg-gradient-to-r from-primary/10 via-nature-accent/10 to-primary/10">
        <div className="container mx-auto px-4 text-center space-y-6">
          <h2 className="text-4xl font-bold">Ready to Protect Wildlife?</h2>
          <p className="text-lg text-muted-foreground max-w-2xl mx-auto">
            Join conservation teams worldwide using EcoSense to safeguard endangered species and combat poaching
          </p>
          <div className="flex flex-col sm:flex-row gap-4 justify-center pt-4">
            <Link to="/register">
              <Button size="lg" className="text-lg px-8">
                Create Account
              </Button>
            </Link>
            <Link to="/login">
              <Button size="lg" variant="outline" className="text-lg px-8">
                Sign In
              </Button>
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
};

export default Home;
