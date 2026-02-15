
import React from 'react';
import { cn } from '../../lib/utils';

interface LayoutProps {
  children: React.ReactNode;
  className?: string;
}

export const Layout: React.FC<LayoutProps> = ({ children, className }) => {
  return (
    <div className={cn("h-screen w-screen bg-gray-950 text-gray-100 overflow-hidden flex", className)}>
      {children}
    </div>
  );
};
