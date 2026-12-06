import React, { createContext, useContext, useEffect, useState } from "react";

/** Location shape */
export interface UserLocation {
  lat: number;
  lon: number;
  accuracy?: number;
  timestamp?: number;
  source?: "geolocation" | "manual" | "fallback";
}

interface LocationContextType {
  location: UserLocation | null;
  setLocation: (loc: UserLocation | null) => void;
  requestLocation: () => void;
  permissionState: "unknown" | "granted" | "denied";
}

/** default context */
const LocationContext = createContext<LocationContextType | undefined>(undefined);

/** Provider component */
export const LocationProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [location, setLocation] = useState<UserLocation | null>(null);
  const [permissionState, setPermissionState] = useState<"unknown" | "granted" | "denied">("unknown");

  useEffect(() => {
    // Check permission status if available
    if (navigator.permissions && (navigator.permissions as any).query) {
      try {
        (navigator.permissions as any).query({ name: "geolocation" }).then((res: any) => {
          setPermissionState(res.state === "granted" ? "granted" : res.state === "denied" ? "denied" : "unknown");
          res.onchange = () => {
            setPermissionState(res.state === "granted" ? "granted" : res.state === "denied" ? "denied" : "unknown");
          };
        });
      } catch (e) {
        // ignore older browsers
      }
    }
    // Try to get location on mount
    requestLocation();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const requestLocation = () => {
    if (!("geolocation" in navigator)) {
      setPermissionState("denied");
      console.warn("Geolocation is not available in this browser");
      return;
    }

    navigator.geolocation.getCurrentPosition(
      (pos) => {
        const loc: UserLocation = {
          lat: pos.coords.latitude,
          lon: pos.coords.longitude,
          accuracy: pos.coords.accuracy,
          timestamp: pos.timestamp,
          source: "geolocation",
        };
        console.info("Location obtained:", loc);
        setLocation(loc);
        setPermissionState("granted");
      },
      (err) => {
        console.warn("Geolocation error:", err);
        setPermissionState("denied");
        // DO NOT set a wrong hardcoded fallback here — keep null so it's obvious
        // Optional fallback example (commented):
        // setLocation({ lat: 17.442406, lon: 78.407270, source: "fallback" });
      },
      {
        enableHighAccuracy: true,
        timeout: 20000,
        maximumAge: 0,
      }
    );
  };

  return (
    <LocationContext.Provider value={{ location, setLocation, requestLocation, permissionState }}>
      {children}
    </LocationContext.Provider>
  );
};

export const useLocation = () => {
  const ctx = useContext(LocationContext);
  if (!ctx) throw new Error("useLocation must be used within LocationProvider");
  return ctx;
};
