import { NavLink } from 'react-router-dom';
import './Navbar.css';

export default function Navbar() {
  return (
    <nav className="navbar">
      <span className="navbar-brand">RUL Predictor</span>
      <div className="navbar-links">
        <NavLink to="/" end className={({ isActive }) => isActive ? 'active' : ''}>Dashboard</NavLink>
        <NavLink to="/predict" className={({ isActive }) => isActive ? 'active' : ''}>Predict</NavLink>
        <NavLink to="/train" className={({ isActive }) => isActive ? 'active' : ''}>Train</NavLink>
        <NavLink to="/models" className={({ isActive }) => isActive ? 'active' : ''}>Models</NavLink>
      </div>
    </nav>
  );
}
