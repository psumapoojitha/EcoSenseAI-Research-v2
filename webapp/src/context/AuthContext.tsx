import React, { createContext, useContext, useState, useEffect } from 'react';

export type UserRole = 'ranger' | 'analyst' | 'admin';

interface User {
  id: string;
  email: string;
  name: string;
  role: UserRole;
}

interface AuthContextType {
  user: User | null;
  isAuthenticated: boolean;
  login: (email: string, password: string) => Promise<void>;
  register: (email: string, password: string, name: string, role: UserRole) => Promise<void>;
  logout: () => void;
}

const AuthContext = createContext<AuthContextType | undefined>(undefined);

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [user, setUser] = useState<User | null>(null);

  useEffect(() => {
    // TODO: Check for existing session/JWT token
    const savedUser = localStorage.getItem('ecosense_user');
    if (savedUser) {
      setUser(JSON.parse(savedUser));
    }
  }, []);

  const login = async (email: string, password: string) => {
    // TODO: Replace with actual API call + JWT validation
    // Mock login for now
    const mockUser: User = {
      id: '1',
      email,
      name: email.split('@')[0],
      role: 'ranger', // Default role for demo
    };
    
    setUser(mockUser);
    localStorage.setItem('ecosense_user', JSON.stringify(mockUser));
  };

  const register = async (email: string, password: string, name: string, role: UserRole) => {
    // TODO: Replace with actual API registration
    const newUser: User = {
      id: Date.now().toString(),
      email,
      name,
      role,
    };
    
    setUser(newUser);
    localStorage.setItem('ecosense_user', JSON.stringify(newUser));
  };

  const logout = () => {
    setUser(null);
    localStorage.removeItem('ecosense_user');
  };

  return (
    <AuthContext.Provider value={{ user, isAuthenticated: !!user, login, register, logout }}>
      {children}
    </AuthContext.Provider>
  );
};

export const useAuth = () => {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error('useAuth must be used within AuthProvider');
  }
  return context;
};
