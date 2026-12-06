# EcoSense - Acoustic Anti-Poaching Detection System

![EcoSense](https://img.shields.io/badge/EcoSense-Wildlife%20Protection-2E7D32?style=for-the-badge)
![React](https://img.shields.io/badge/React-18.3-61DAFB?style=for-the-badge&logo=react)
![TypeScript](https://img.shields.io/badge/TypeScript-5.0-3178C6?style=for-the-badge&logo=typescript)

A professional-grade web application for real-time acoustic poaching detection using AI-powered analysis. Built with React, TypeScript, and Tailwind CSS.

## 🌟 Features

### Core Functionality
- **Real-time Acoustic Detection**: AI-powered analysis of environmental sounds
- **Multiple Data Sources**:
  - 📤 Audio file upload (.wav, .mp3, .webm)
  - 📡 IoT sensor feed integration
  - 🎤 Local microphone as virtual sensor
- **Role-Based Access Control**: Three user roles with distinct permissions
  - 🛡️ **Park Ranger**: High-priority threat monitoring
  - 📊 **System Analyst**: Comprehensive data analysis
  - ⚙️ **Administrator**: Full system management
- **GIS Integration**: Location-based detection with map visualization
- **Real-time Alerts**: Instant notifications for high-priority threats

### Technical Features
- Modern, responsive forest-themed UI
- Glass-morphism design with smooth animations
- Context-based state management
- Modular component architecture
- TypeScript for type safety
- Real-time audio chunking and streaming

## 🚀 Getting Started

### Prerequisites
- Node.js 16+ and npm
- Modern web browser with microphone access (for sensor mode)
- Backend API running at `http://localhost:5000` (configurable)

### Installation

```bash
# Clone the repository
git clone <YOUR_GIT_URL>
cd ecosense

# Install dependencies
npm install

# Start development server
npm run dev
```

The application will be available at `http://localhost:8080`

### Environment Configuration

Create a `.env` file in the root directory:

```env
VITE_API_URL=http://localhost:5000
```

## 🎯 Usage Guide

### First Time Setup

1. **Register an Account**
   - Navigate to `/register`
   - Choose your role (Ranger, Analyst, or Admin)
   - Complete registration

2. **Login**
   - Use your credentials at `/login`
   - You'll be redirected to the home page

3. **Configure Data Source**
   - Go to Settings (⚙️ icon in header)
   - Select your preferred mode:
     - **Upload Mode**: Manual audio file upload
     - **Microphone Mode**: Real-time browser microphone streaming
     - **Sensor Mode**: IoT device integration (requires backend setup)

### Using Microphone Mode

1. Enable microphone permissions when prompted
2. The system will:
   - Record 1-second audio chunks
   - Send each chunk to `/predict` endpoint
   - Display alerts for non-background events
   - Show high-priority threats (Gunshot, Chainsaw) as popup alerts

### Role-Specific Dashboards

Access your role-specific dashboard:
- Rangers: `/dashboard/ranger`
- Analysts: `/dashboard/analyst`
- Admins: `/dashboard/admin`

## 🏗️ Project Structure

```
src/
├── components/         # Reusable UI components
│   ├── Header.tsx
│   ├── Footer.tsx
│   ├── LoaderOverlay.tsx
│   ├── AlertPopup.tsx
│   ├── MapPreview.tsx
│   ├── AudioUpload.tsx
│   └── MicrophoneSensorPanel.tsx
├── context/           # React Context providers
│   ├── AuthContext.tsx
│   ├── SettingsContext.tsx
│   └── DetectionContext.tsx
├── pages/             # Route pages
│   ├── Home.tsx
│   ├── Login.tsx
│   ├── Register.tsx
│   ├── Settings.tsx
│   └── Dashboard/
│       ├── RangerDashboard.tsx
│       ├── AnalystDashboard.tsx
│       └── AdminDashboard.tsx
├── services/          # API and service layer
│   ├── api.ts
│   └── sensors.ts
└── App.tsx           # Main application
```

## 🔌 Backend Integration

### Required API Endpoints

#### POST `/predict`
Analyzes audio and returns prediction

**Request (FormData):**
```
audio: <audio-blob>
location: "lat,lon"
source: "upload" | "microphone" | "sensor"
```

**Response:**
```json
{
  "prediction": "Gunshot",
  "confidence": 95.3,
  "eventType": "Threat",
  "timestamp": "2024-01-01T12:00:00Z",
  "location": { "lat": -1.2921, "lon": 36.8219 },
  "static_map_image_url": "https://...",
  "google_maps_url": "https://...",
  "apple_maps_url": "https://..."
}
```

#### GET `/sensor-feed`
Returns array of recent sensor events (optional for IoT mode)

## 🎨 Design System

The application uses a forest conservation theme with:
- Primary Green: `#2E7D32` (HSL: 123, 45%, 33%)
- Soft Green: `#A5D6A7` (HSL: 120, 42%, 75%)
- Glass-morphism effects
- Smooth animations
- Responsive design

All colors are defined using HSL in `src/index.css` and `tailwind.config.ts`.

## 🔐 Security Notes

Current implementation uses local storage for demo purposes. For production:

- [ ] Implement JWT authentication
- [ ] Add secure session management
- [ ] Enable HTTPS
- [ ] Add rate limiting
- [ ] Implement CSRF protection
- [ ] Add input validation and sanitization

## 🚧 Future Enhancements

- [ ] Database persistence for detections
- [ ] Real-time WebSocket connections for IoT sensors
- [ ] Advanced analytics and heatmaps
- [ ] Historical data visualization
- [ ] Export functionality (CSV, PDF reports)
- [ ] Email/SMS alert notifications
- [ ] Multi-language support
- [ ] Offline mode with service workers

## 📱 Browser Support

- Chrome/Edge 90+
- Firefox 88+
- Safari 14+

**Note**: Microphone mode requires HTTPS in production (localhost works with HTTP).

## 🤝 Contributing

This is a production-ready template. To extend:

1. **Add new detection types**: Update backend model and UI components
2. **Integrate real IoT sensors**: Implement WebSocket connection in `services/sensors.ts`
3. **Add database**: Integrate with your preferred backend (Supabase, Firebase, etc.)
4. **Enhance dashboards**: Add charts using Recharts (already installed)

## 📄 License

MIT License - feel free to use for wildlife conservation projects.

## 🙏 Acknowledgments

Built for wildlife protection and conservation efforts worldwide. Special thanks to park rangers and conservationists fighting to protect our planet's biodiversity.

---

**For questions or support**: Contact your system administrator or check the backend API documentation.
