import { Toaster } from "@/components/ui/toaster";
import { Toaster as Sonner } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import { AuthProvider } from "@/context/AuthContext";
import { SettingsProvider } from "@/context/SettingsContext";
import { DetectionProvider } from "@/context/DetectionContext";
import Header from "@/components/Header";
import Footer from "@/components/Footer";
import Home from "./pages/Home";
import Detection from "./pages/Detection";
import Login from "./pages/Login";
import Register from "./pages/Register";
import RangerDashboard from "./pages/Dashboard/RangerDashboard";
import AnalystDashboard from "./pages/Dashboard/AnalystDashboard";
import AdminDashboard from "./pages/Dashboard/AdminDashboard";
import RangerSettings from "./pages/Settings/RangerSettings";
import AnalystSettings from "./pages/Settings/AnalystSettings";
import AdminSettings from "./pages/Settings/AdminSettings";
import NotFound from "./pages/NotFound";

const queryClient = new QueryClient();

const App = () => (
  <QueryClientProvider client={queryClient}>
    <TooltipProvider>
      <AuthProvider>
        <SettingsProvider>
          <DetectionProvider>
            <BrowserRouter>
              <div className="flex flex-col min-h-screen">
                <Header />
                <main className="flex-1">
                  <Routes>
                    <Route path="/" element={<Home />} />
                    <Route path="/detection" element={<Detection />} />
                    <Route path="/login" element={<Login />} />
                    <Route path="/register" element={<Register />} />
                    <Route path="/dashboard/ranger" element={<RangerDashboard />} />
                    <Route path="/dashboard/analyst" element={<AnalystDashboard />} />
                    <Route path="/dashboard/admin" element={<AdminDashboard />} />
                    <Route path="/settings/ranger" element={<RangerSettings />} />
                    <Route path="/settings/analyst" element={<AnalystSettings />} />
                    <Route path="/settings/admin" element={<AdminSettings />} />
                    <Route path="*" element={<NotFound />} />
                  </Routes>
                </main>
                <Footer />
              </div>
            </BrowserRouter>
            <Toaster />
            <Sonner />
          </DetectionProvider>
        </SettingsProvider>
      </AuthProvider>
    </TooltipProvider>
  </QueryClientProvider>
);

export default App;
